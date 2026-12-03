import logging

import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from torch.nn import functional as F

from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import (
    Blip2Base,
    disabled_train,
)
from utility import get_closs


class BlockOrthogonalFeatureTransform(nn.Module):
    """Apply a blockwise orthogonal Cayley transform."""

    def __init__(self, dim=768, block_dim=64):
        super().__init__()
        assert dim % block_dim == 0

        self.dim = dim
        self.block_dim = block_dim
        self.num_blocks = dim // block_dim

        self.A_raw = nn.Parameter(
            torch.zeros(self.num_blocks, block_dim, block_dim)
        )

    def matrix(self):
        A_raw = self.A_raw.float()
        A = A_raw - A_raw.transpose(-1, -2)

        I = torch.eye(
            self.block_dim,
            device=A.device,
            dtype=A.dtype
        ).unsqueeze(0)

        Q = torch.linalg.solve(
            I + 0.5 * A,
            I - 0.5 * A
        )

        return Q.to(self.A_raw.dtype)

    def forward_with_q(self, x, Q):
        B, N, D = x.shape
        assert D == self.dim

        x_blk = x.reshape(B, N, self.num_blocks, self.block_dim)

        z_blk = torch.einsum(
            "bngd,gdk->bngk",
            x_blk,
            Q
        )

        return z_blk.reshape(B, N, D)

    def inverse_with_q(self, z, Q):
        B, N, D = z.shape
        assert D == self.dim

        z_blk = z.reshape(B, N, self.num_blocks, self.block_dim)

        x_blk = torch.einsum(
            "bngd,gkd->bngk",
            z_blk,
            Q
        )

        return x_blk.reshape(B, N, D)

def sinkhorn_log_domain(p, q, cost, reg=0.05, niter=100, tol=1e-3):
    """Compute a transport plan with log-domain Sinkhorn iterations."""
    B, M, _ = cost.shape
    device = cost.device

    def lse(A):
        max_A = A.max(dim=-1, keepdim=True)[0]
        return torch.log(torch.exp(A - max_A).sum(dim=-1, keepdim=True) + 1e-10) + max_A

    u = torch.zeros(B, M, device=device)
    v = torch.zeros(B, M, device=device)

    for _ in range(niter):
        u_prev = u
        M = (-cost + u.unsqueeze(2) + v.unsqueeze(1)) / reg
        u = reg * (torch.log(p) - lse(M).squeeze(-1)) + u

        M = (-cost + u.unsqueeze(2) + v.unsqueeze(1)) / reg
        v = reg * (torch.log(q) - lse(M.transpose(-2, -1)).squeeze(-1)) + v

        if (u - u_prev).abs().max() < tol:
            break

    M_final = (-cost + u.unsqueeze(2) + v.unsqueeze(1)) / reg
    pi = M_final.exp()
    return pi


def partial_ot(cost, rho=0.8, reg=0.05, niter=100):
    """Compute a partial transport plan using a dustbin."""
    B, M, _ = cost.shape
    device = cost.device

    xi = 1e2 * cost.max()
    A = cost.max()

    p = torch.ones(B, M, device=device) / M
    q = torch.ones(B, M, device=device) / M

    C_aug = torch.cat([cost, xi * torch.ones(B, M, 1, device=device)], dim=2)
    C_aug = torch.cat([C_aug, xi * torch.ones(B, 1, M + 1, device=device)], dim=1)
    C_aug[:, -1, -1] = 2 * xi + A

    dustbin_mass = (p.sum(dim=1) - rho).unsqueeze(1)
    p_aug = torch.cat([p, dustbin_mass], dim=1)
    q_aug = torch.cat([q, dustbin_mass], dim=1)

    pi_aug = sinkhorn_log_domain(p_aug, q_aug, C_aug, reg=reg, niter=niter)
    pi = pi_aug[:, :-1, :-1]
    return pi


def ot_plan_to_masks(plan, rho):
    """Return the preserved row and column probabilities from the OT plan."""
    row = plan.sum(-1) * plan.shape[-1]
    col = plan.sum(-2) * plan.shape[-1]
    row, col = row / rho, col / rho
    return row.clamp(0, 1), col.clamp(0, 1)


class MaskPredictor(nn.Module):
    """Predict static and dynamic masks from reference tokens and text."""
    def __init__(self, d_model_img=384, d_model_txt=768, nhead=4, num_blocks=4):
        super().__init__()
        self.num_blocks = num_blocks
        self.text_proj = nn.Linear(d_model_txt, d_model_img)
        self.ca = nn.MultiheadAttention(embed_dim=d_model_img, num_heads=nhead,
                                        batch_first=True)
        self.norm = nn.LayerNorm(d_model_img)
        self.mlp = nn.Sequential(
            nn.Linear(d_model_img, d_model_img // 2),
            nn.GELU(),
            nn.Linear(d_model_img // 2, num_blocks),
        )

        self.image_norm = nn.LayerNorm(d_model_img)
        self.attended_norm = nn.LayerNorm(d_model_img)
        interaction_width = max(1, d_model_img // 6)
        self.interaction_mlp = nn.Sequential(
            nn.Linear(3 * d_model_img, interaction_width),
            nn.GELU(),
            nn.Linear(interaction_width, num_blocks),
        )

    def forward(self, ref_latent, text_embeds, text_attention_mask):
        text_features = self.text_proj(text_embeds)
        key_padding_mask = (text_attention_mask == 0)
        attn_out, _ = self.ca(query=ref_latent, key=text_features,
                              value=text_features, key_padding_mask=key_padding_mask)
        image_norm = self.image_norm(ref_latent)
        attended_norm = self.attended_norm(attn_out)
        interaction = torch.cat(
            (
                attended_norm,
                image_norm * attended_norm,
                image_norm - attended_norm,
            ),
            dim=-1,
        )
        logit_dynamic = self.interaction_mlp(interaction)
        mask_static = torch.sigmoid(-logit_dynamic)
        mask_dynamic = 1.0 - mask_static
        return mask_static, mask_dynamic, logit_dynamic


@registry.register_model("rebind")
class Rebind(Blip2Base):
    """Retrieve target images from reference images and modification text."""

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()

        self.tokenizer = self.init_tokenizer()

        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        if freeze_vit:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logging.info("freeze vision encoder")
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features, cross_attention_freq
        )

        self.Qformer.config.gradient_checkpointing = True
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.fusion_encoder_proj = nn.Linear(
            self.Qformer.config.hidden_size, self.Qformer.config.encoder_width
        )

        self.d2t_proj = nn.Linear(self.visual_encoder.num_features, self.visual_encoder.num_features)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, self.Qformer.config.hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)

        self.ref_transform = None
        self._Q = None

        self.swap_fused_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.swap_tgt_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.swap_alpha = 0.0  # set by training loop per epoch

        self.inn_rho = None
        self.inn_sinkhorn_reg = None
        self.inn_sinkhorn_iter = None
        self.inn_block_dim = None
        self.ot_diagnostics = {}

    def _partial_ot(self, cost):
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            return partial_ot(cost.float(), rho=self.inn_rho,
                              reg=self.inn_sinkhorn_reg, niter=self.inn_sinkhorn_iter)

    def build_inn(self, inn_block_dim):
        D = self.Qformer.config.hidden_size
        assert D % inn_block_dim == 0, f"hidden_size {D} must be divisible by inn_block_dim {inn_block_dim}"
        self.inn_block_dim = inn_block_dim
        self.ref_transform = BlockOrthogonalFeatureTransform(dim=D, block_dim=inn_block_dim)
        self.ref_transform = self.ref_transform.to(
            device=next(self.parameters()).device,
            dtype=next(self.parameters()).dtype)
        self.inn_block_num = D // inn_block_dim
        self.mask_predictor = MaskPredictor(d_model_img=D, d_model_txt=D, nhead=4, num_blocks=self.inn_block_num)
        self.mask_predictor = self.mask_predictor.to(
            device=next(self.parameters()).device,
            dtype=next(self.parameters()).dtype)

    def _map_forward(self, x):
        Q = self._Q.to(device=x.device, dtype=x.dtype)
        return self.ref_transform.forward_with_q(x, Q)

    def _map_reverse(self, x):
        Q = self._Q.to(device=x.device, dtype=x.dtype)
        return self.ref_transform.inverse_with_q(x, Q)

    def _block_mask_to_feature_mask(self, mask_blk):
        """Expand each block mask over its features."""
        block_dim = self.ref_transform.block_dim

        return mask_blk.repeat_interleave(
            repeats=block_dim,
            dim=-1,
        )

    def _compute_swap_infonce(self, q_latent, k_latent, labels, pn_loss):
        """Reverse-map both latents and score each query against all target tokens."""
        q_rev = self._map_reverse(q_latent)
        k_rev = self._map_reverse(k_latent)
        z_q = F.normalize(self.vision_proj(q_rev)[:, 0, :], dim=-1)
        z_k = F.normalize(self.vision_proj(k_rev), dim=-1)
        sim = torch.einsum("qd,ntd->qnt", z_q, z_k).max(dim=-1).values
        return self.robust_infoNCE(sim, labels, pn_loss)

    @torch.no_grad()
    def vit_encode(self, image):
        return self.visual_encoder(image)

    # Image Encoder
    def encode_image(self, image_embeds, query_tokens=None, ln=True):
        """Encode visual features with the Q-Former."""
        if ln:
            with self.maybe_autocast():
                image_embeds = self.ln_vision(image_embeds)
            image_embeds = image_embeds.float()  # ensure float32 for Q-former (ViT-L features are fp16)
        if query_tokens is None:
            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image_embeds.device
        )
        image_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return image_output.last_hidden_state

    def encode_prompt(self, prompt_tokens, text_tokens):
        """Fuse the learned prompts with the modification text."""
        query_tokens = self.query_tokens.expand(prompt_tokens.shape[0], -1, -1)
        query_atts = torch.ones(
            query_tokens.shape[:-1], dtype=torch.long, device=prompt_tokens.device
        )
        prompt_atts = torch.ones(
            prompt_tokens.shape[:-1], dtype=torch.long, device=prompt_tokens.device
        )
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=self.fusion_encoder_proj(prompt_tokens),
            encoder_attention_mask=prompt_atts,
        )
        return F.normalize(self.text_proj(fusion_output.last_hidden_state[:, 0, :]), dim=-1)

    def encode_fusion_tokens(self, F_image, text_tokens):
        """Fuse image tokens with the modification text and return the query outputs."""
        query_tokens = self.query_tokens.expand(F_image.shape[0], -1, -1)
        query_atts = torch.ones(
            query_tokens.shape[:-1], dtype=torch.long, device=F_image.device
        )
        image_atts = torch.ones(
            F_image.shape[:-1], dtype=torch.long, device=F_image.device
        )
        assert F_image.shape[:-1] == (text_tokens.input_ids.shape[0], 32)
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=self.fusion_encoder_proj(F_image),
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return fusion_output.last_hidden_state[:, :query_tokens.shape[1], :]

    @torch.no_grad()
    def per_loss(self, reference_embeds, target_embeds, captions):
        F_r = self.encode_image(reference_embeds)
        F_t = self.encode_image(target_embeds)
        sim_i2t = self.inference(F_r, F_t, captions)
        loss = - (sim_i2t / self.temp).log_softmax(1).diag()
        return loss, sim_i2t.diag()

    def robust_infoNCE(self, scores, labels, pn_loss):
        eps=1e-7
        self.temp.data = torch.clamp(self.temp.data, min=1e-2)
        scores = scores.float()  # ensure float32 under AMP (temp is float32 param)
        i2t = (scores / self.temp).softmax(1)
        i2t = torch.clamp(i2t, min=eps, max=1-eps)
        target=torch.arange(scores.shape[0]).to(scores.device)
        clean_mask = labels.to(bool)
        noise_mask = ~clean_mask
        ploss = get_closs(i2t[clean_mask], target[clean_mask], pn_loss['positive_loss'])
        nloss = get_closs(i2t[noise_mask], target[noise_mask], pn_loss['negative_loss'])
        trade_off = pn_loss['trade_off']
        return trade_off * ploss + (1 - trade_off) * nloss

    def forward(self, samples, labels=None, pn_loss=None):
        image_embeds = samples["image"]
        target_embeds = samples["target"]
        text = samples["text_input"]
        image_embeds = self.ln_vision(image_embeds).float()
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image_embeds.device)
        text_tokens = text_tokens.to(image_embeds.device)

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        F_reference = self.encode_image(image_embeds, query_tokens, ln=False)
        target_embeds = self.ln_vision(target_embeds).float()
        F_target = self.encode_image(target_embeds, query_tokens, ln=False)

        text_outputs = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        text_embeds = text_outputs.last_hidden_state

        self._Q = self.ref_transform.matrix()
        ref_latent = self._map_forward(F_reference)
        tgt_latent = self._map_forward(F_target)

        B, N, _ = ref_latent.shape
        G = self.ref_transform.num_blocks
        block_dim = self.ref_transform.block_dim
        M = N * G

        ref_units = ref_latent.reshape(B, N, G, block_dim).reshape(B, M, block_dim)
        tgt_units = tgt_latent.reshape(B, N, G, block_dim).reshape(B, M, block_dim)

        ref_norm = F.normalize(ref_units, dim=-1)
        tgt_norm = F.normalize(tgt_units, dim=-1)

        sim = torch.matmul(ref_norm, tgt_norm.transpose(-2, -1))
        cost = 1.0 - sim
        Pi = self._partial_ot(cost).to(ref_latent.dtype)

        mask_ref_static_ot, mask_tgt_static_ot = ot_plan_to_masks(
            Pi, self.inn_rho)

        mask_ref_static_ot = mask_ref_static_ot.reshape(B, N, G)
        mask_tgt_static_ot = mask_tgt_static_ot.reshape(B, N, G)
        mask_ref_static_pred, _, logit_dynamic = self.mask_predictor(
            ref_latent,
            text_embeds,
            text_tokens.attention_mask,
        )

        with torch.cuda.amp.autocast(enabled=False):
            lmask = F.binary_cross_entropy_with_logits(
                (-logit_dynamic).float(), mask_ref_static_ot.float())
        loss_dict = {"lmask": lmask}
        with torch.no_grad():
            self.ot_diagnostics = {
                "diag_ot_label_mean": float(mask_ref_static_ot.float().mean()),
                "diag_ot_label_gt099": float((mask_ref_static_ot > .99).float().mean()),
                "diag_mask_mean": float(mask_ref_static_pred.float().mean()),
                "diag_mask_between_std": float(mask_ref_static_pred.float().std(0, unbiased=False).mean()),
            }
        alpha = self.swap_alpha

        mask_ref_static_use = (
            alpha * mask_ref_static_pred
            + (1.0 - alpha) * mask_ref_static_ot
        )

        mask_ref_static_full = self._block_mask_to_feature_mask(mask_ref_static_use)
        mask_ref_dynamic_full = 1.0 - mask_ref_static_full

        mask_tgt_static_full = self._block_mask_to_feature_mask(mask_tgt_static_ot)
        mask_tgt_dynamic_full = 1.0 - mask_tgt_static_full

        ref_static = ref_latent * mask_ref_static_full
        ref_dynamic = ref_latent * mask_ref_dynamic_full

        tgt_static = tgt_latent * mask_tgt_static_full
        tgt_dynamic = tgt_latent * mask_tgt_dynamic_full

        dynamic_fused = self.encode_fusion_tokens(
            ref_dynamic, text_tokens)

        fused_main = ref_static + dynamic_fused
        fused_r2t = ref_static + tgt_dynamic
        fused_key2 = tgt_static + dynamic_fused

        F_tgt_orig = F_target
        F_target = self._map_reverse(tgt_latent)

        z_target = F.normalize(self.vision_proj(F_target), dim=-1)

        fused_main_rev = self._map_reverse(fused_main)
        z_query = F.normalize(self.vision_proj(fused_main_rev[:, 0, :]), dim=-1)
        z_tgt_tok = F.normalize(self.vision_proj(F_tgt_orig), dim=-1)
        sim_main = torch.einsum("qd,ntd->qnt", z_query, z_tgt_tok).max(dim=-1).values

        lswap_main = self.robust_infoNCE(sim_main, labels, pn_loss)

        lswap_aux2 = self._compute_swap_infonce(fused_r2t, fused_key2, labels, pn_loss)

        prompt_tokens = self.prompt_tokens.expand(image_embeds.shape[0], -1, -1)
        z_pm = self.encode_prompt(prompt_tokens, text_tokens)
        sim_p2t = torch.matmul(
            z_pm.unsqueeze(1).unsqueeze(1), z_target.permute(0, 2, 1)
        ).squeeze()
        sim_p2t, _ = sim_p2t.max(-1)
        lpm = self.robust_infoNCE(sim_p2t, labels, pn_loss)

        loss_dict["lswap_main"] = lswap_main + lpm
        loss_dict["lswap_aux2"] = lswap_aux2
        return loss_dict

    @torch.no_grad()
    def inference(self, F_reference, F_target, text):
        text_tokens = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(F_reference.device)

        z_target = F.normalize(self.vision_proj(F_target), dim=-1)

        text_outputs = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        text_embeds = text_outputs.last_hidden_state

        self._Q = self.ref_transform.matrix()
        ref_latent = self._map_forward(F_reference)

        mask_static_blk, _, _ = self.mask_predictor(
            ref_latent,
            text_embeds,
            text_tokens.attention_mask,
        )

        mask_static_full = self._block_mask_to_feature_mask(mask_static_blk)
        mask_dynamic_full = 1.0 - mask_static_full

        ref_static = ref_latent * mask_static_full
        ref_dynamic = ref_latent * mask_dynamic_full
        dynamic_fused = self.encode_fusion_tokens(
            ref_dynamic, text_tokens)

        fused = ref_static + dynamic_fused
        F_fused = self._map_reverse(fused)
        z_rm_new = F.normalize(self.vision_proj(F_fused[:, 0, :]), dim=-1)

        return torch.einsum("qd,ntd->qnt", z_rm_new, z_target).max(dim=-1).values

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        cross_attention_freq = cfg.get("cross_attention_freq", 2)

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )
        model.load_checkpoint_from_config(cfg)

        return model
