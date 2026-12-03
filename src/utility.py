import pathlib
import os
from typing import List
import torchvision.transforms.functional as F
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
import torch
import logging
import time
import sys
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
import numpy as np
import json
import copy
import random


dir_path = os.path.dirname(os.path.dirname(__file__))
base_path = pathlib.Path(dir_path)

device = torch.device('cuda')


def generate_randomized_fiq_caption(flattened_captions: List[str]) -> List[str]:
    """
    Function which randomize the FashionIQ training captions in four way: (a) cap1 and cap2 (b) cap2 and cap1 (c) cap1
    (d) cap2
    :param flattened_captions: the list of caption to randomize, note that the length of such list is 2*batch_size since
     to each triplet are associated two captions
    :return: the randomized caption list (with length = batch_size)
    """
    captions = []
    for i in range(0, len(flattened_captions), 2):
        random_num = random.random()
        if random_num < 0.25:
            captions.append(
                f"{flattened_captions[i].strip('.?, ').capitalize()} and {flattened_captions[i + 1].strip('.?, ')}")
        elif 0.25 < random_num < 0.5:
            captions.append(
                f"{flattened_captions[i + 1].strip('.?, ').capitalize()} and {flattened_captions[i].strip('.?, ')}")
        elif 0.5 < random_num < 0.75:
            captions.append(f"{flattened_captions[i].strip('.?, ').capitalize()}")
        else:
            captions.append(f"{flattened_captions[i + 1].strip('.?, ').capitalize()}")
    return captions


def set_device(i):
    global device
    
    if str(i) == '-1':
        device = torch.device('cpu')
        print("debugging... setting device to 'cpu' ")
        return
    
    torch.cuda.set_device(f"cuda:{i}")
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{i}')
    else:
        device = torch.device('cpu')
    return
    

def get_closs(i2t, target, loss_name=None):
    loss = torch.tensor(0.).to(i2t.device)
    bs = i2t.shape[0]
    if bs == 0:
        return loss
    if loss_name == 'None' or loss_name is None:
        return loss
    if loss_name == 'RCL':
        mask = torch.ones_like(i2t).to(float).to(i2t.device)
        mask[torch.arange(bs), target] = 0.
        loss = - ((1. - i2t).log() * mask).sum() / bs
        return loss
    if loss_name == 'infoNCE':
        mask = torch.zeros_like(i2t).to(float).to(i2t.device)
        mask[torch.arange(bs), target] = 1.
        loss = - (i2t.log() * mask).sum() / bs
        return loss
    raise ValueError('loss name is invalid')

def get_aloss(left, right, loss_name=None):
    bs = left.shape[0]
    loss = torch.tensor(0.).to(left.device)
    mse_criterion = torch.nn.MSELoss()
    sml1_criterion = torch.nn.SmoothL1Loss()
    if bs == 0:
        return loss
    if loss_name is None or loss_name == 'None':
        return loss
    if loss_name == 'MSE':
        loss = mse_criterion(left, right)
        return loss
    if loss_name == 'SmoothL1':
        loss = sml1_criterion(left, right)
        return loss
    raise ValueError('loss name is invalid')

def robust_mse(left, right, labels, pn_loss):
    clean_mask = labels.to(bool)
    noise_mask = ~clean_mask
    ploss = get_aloss(left[clean_mask], right[clean_mask], pn_loss['positive_align_loss'])
    nloss = get_aloss(left[noise_mask], right[noise_mask], pn_loss['negative_align_loss']) 
    trade_off = pn_loss['trade_off_align']
    loss_dca = trade_off * ploss + (1-trade_off) * nloss
    return loss_dca

class TargetPad:
    """
    Pad the image if its aspect ratio is above a target ratio.
    Pad the image to match such target ratio
    """

    def __init__(self, target_ratio: float, size: int):
        """
        :param target_ratio: target ratio
        :param size: preprocessing output dimension
        """
        self.size = size
        self.target_ratio = target_ratio

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / min(w, h)
        if actual_ratio < self.target_ratio:  # check if the ratio is above or below the target ratio
            return image
        scaled_max_wh = max(w, h) / self.target_ratio  # rescale the pad to match the target ratio
        hp = max(int((scaled_max_wh - w) / 2), 0)
        vp = max(int((scaled_max_wh - h) / 2), 0)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, 0, 'constant')
    
def _convert_image_to_rgb(image):
    return image.convert("RGB")   

def targetpad_transform(target_ratio: float, dim: int):
    """
    CLIP-like preprocessing transform computed after using TargetPad pad
    :param target_ratio: target ratio for TargetPad
    :param dim: image output dimension
    :return: CLIP-like torchvision Compose transform
    """
    return Compose([
        TargetPad(target_ratio, dim),
        Resize(dim, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(dim),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    
def get_log(dataset_name, exp_name):
    if not os.path.exists(base_path /'log_REBIND'):
        os.mkdir(base_path / 'log_REBIND')
    if not os.path.exists(base_path / 'log_REBIND' / dataset_name):
        os.mkdir(base_path / 'log_REBIND' / dataset_name)
    timestamp = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime(time.time()))
    if exp_name:
        log_folder_path = base_path / 'log_REBIND' / dataset_name / exp_name
    else:
        log_folder_path = base_path / 'log_REBIND' / dataset_name / timestamp
    if not os.path.exists(log_folder_path):
        os.mkdir(log_folder_path)
    log_format = '%(asctime)s: %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')
    log_file_path = log_folder_path / 'process.log'
    fh = logging.FileHandler(log_file_path)
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)
    return log_folder_path, timestamp

def get_log_simple(file_path):
    log_format = '%(asctime)s: %(message)s'
    date_format = '%Y-%m-%d-%H-%M-%S'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt=date_format)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    fh = logging.FileHandler(file_path)
    fh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logging.getLogger().addHandler(fh)
    return file_path

class Params:
    bool_initialize = False
    @staticmethod
    def initialize(args):
        global params
        if Params.bool_initialize:

            print("️️params have been initialized!")
            print("This is normal when debugging")
        if args is None:
            raise ValueError('params list should not be None')
        print('Initialize params')
        params.set_params(args)
        Params.bool_initialize = True
    
    def __init__(self):
        pass
    
    def set_params(self, args):
        # basic params:
        self.dataset = args.dataset

        self.save_training = args.save_training
        # basic setting
        self.backbone = args.backbone
        self.num_workers = args.num_workers
        self.weight_decay = args.weight_decay
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.num_epochs = args.num_epochs
        self.seed = args.seed
        self.shuffle_seed = args.shuffle_seed
        
        self.timestamp = args.timestamp
        # method setting
        self.pn_loss = {
            'positive_loss': 'RCL',
            'negative_loss': 'None',
            'positive_align_loss': 'MSE',
            'negative_align_loss': 'MSE',
            'trade_off': 1.0,
            'trade_off_align': 1.0,
        }

        self.warmup_epochs = args.warmup_epochs

        self.threshold = args.threshold
        
        # experiment_name
        self.exp_name = args.exp_name

        # W mapping / UOT hyperparams
        self.inn_rho = args.inn_rho
        self.inn_sinkhorn_reg = args.inn_sinkhorn_reg
        self.inn_sinkhorn_iter = args.inn_sinkhorn_iter
        self.inn_block_dim = args.inn_block_dim

        # swap loss
        self.swap_warmup_epochs = args.swap_warmup_epochs
        self.swap_coef_main = args.swap_coef_main
        self.swap_coef_aux2 = args.swap_coef_aux2
        self.swap_coef_bce = args.swap_coef_bce

        self.output_dir = args.output_dir

    def __call__(self):
        display_dict = copy.deepcopy(self.__dict__)
        keys_to_remove = ['num_workers', 'timestamp']
        for key in keys_to_remove:
            del display_dict[key]
        return display_dict
    
params = Params()

class Partitioner:
    
    def __init__(self, all_positive, threshold, dataset_name):
        self.all_positive = all_positive
        self.threshold = threshold
        self.dataset_name = dataset_name

    def fit_features(self, model, trainloader, txt_processors):
        dataset = trainloader.dataset
        if self.all_positive:
            logging.info('no partition, all positive')
            return torch.ones(len(dataset)) # all clean
        logging.info('fitting partitioner...')
        model.eval()
        data_size = len(dataset)
        loss = torch.zeros(data_size)
        sim = torch.zeros(data_size)
        for reference_name, target_name, captions, index in tqdm(trainloader, ncols=150, mininterval=30):
            reference_images = dataset.get_image_features(reference_name).to(device, non_blocking=True)
            target_images = dataset.get_image_features(target_name).to(device, non_blocking=True)
            if self.dataset_name == 'FashionIQ':
                flattened_captions = np.array(captions).T.flatten().tolist()
                captions = generate_randomized_fiq_caption(flattened_captions)
            captions = [txt_processors['eval'](caption) for caption in captions]
            l, s = model.per_loss(reference_images, target_images, captions)
            for b in range(l.size(0)):
                loss[index[b]] = l[b]
                sim[index[b]] = s[b]
        loss_range = loss.max() - loss.min()
        sim_range = sim.max() - sim.min()
        self.losses = (loss - loss.min()) / loss_range if loss_range > 0 else torch.zeros_like(loss)
        self.sims = (sim - sim.min()) / sim_range if sim_range > 0 else torch.zeros_like(sim)
        input_data = self.losses.reshape(-1, 1).cpu().numpy()
        gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
        gmm.fit(input_data)
        clean_component_idx = gmm.means_.argmin()
        prob = torch.Tensor(gmm.predict_proba(input_data)[:, clean_component_idx])
        pred = (prob > self.threshold) + 0
        area_num = torch.histc(prob, bins=10, min=0.0, max=1.0).to(torch.int).tolist()
        logging.info(f'The counts in the equal areas are: {area_num}')
        clean_pro = pred.sum().item() / pred.shape[0]
        logging.info(f'the proportion of clean samples are {clean_pro}')
        return pred
