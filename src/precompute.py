
import torch
from lavis.models import load_model_and_preprocess
import utility
import data
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import logging
import sys
import argparse
import os

def compute_vit_features(dataset_name, split, precompute_size, num_works, backbone):
    blip_model_name = 'rebind'
    blip_model, _, _ = load_model_and_preprocess(name=blip_model_name, model_type=backbone, is_eval=False, device=utility.device)
    preprocess = utility.targetpad_transform(target_ratio=1.25, dim=224)
    
    dataset_args = argparse.Namespace(backbone=backbone)
    train_gallery = data.get_dataset(dataset_name, preprocess, split, mode='gallery', args=dataset_args)
    
    dataloader = DataLoader(dataset=train_gallery, batch_size=precompute_size,
                            num_workers=num_works, pin_memory=True, drop_last=False, shuffle=False)
    images = []
    image_names = []
    
    logging.info('Start Precomputation')
    logging.info(f'Total image: {len(train_gallery)}')

    for image_name, image in tqdm(dataloader, ncols=80):
        image = image.to(utility.device, non_blocking=True)
        with torch.cuda.amp.autocast():
            images_embes = blip_model.vit_encode(image)
        images_embes = images_embes.cpu()
        images.append(images_embes)
        image_names.extend(image_name)
    logging.info('Done')
    images:torch.Tensor = torch.cat(images, dim=0)
    name_to_idx = {item:i for i, item in enumerate(image_names)}
    logging.info(f'total_shape: {images.shape}')
    logging.info(f'num_type: {images.dtype}')
    return images, name_to_idx

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', help='dataset to compute its Vit features', default='CIRR')
    parser.add_argument('--split', help='the split of the dataset', default='train')
    parser.add_argument('--batch_size', help='the batch_size of vit encoding', type=int, default=512)
    parser.add_argument('--num_works', help='the numworks of a dataloader', type=int, default=8)
    parser.add_argument('--gpu', help='the device index of your gpu', type=int, default=0)
    parser.add_argument('--log_file_name', help='the name of log file', default='precomputation')
    parser.add_argument('--backbone', required=True, choices=['pretrain', 'pretrain_vitL'])
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args() 
    if args.dataset.lower() == 'cirr':
        args.dataset = 'CIRR'
    elif args.dataset.lower() == 'fashioniq':
        args.dataset = 'FashionIQ'
    else:
        raise ValueError(f'The name of dataset {args.dataset} is invalid.')
    
    log_format = '%(asctime)s: %(message)s'
    date_format = '%Y-%m-%d-%H-%M-%S'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt=date_format)
    os.makedirs('./log_REBIND/other', exist_ok=True)
    log_file_path = f'./log_REBIND/other/{args.log_file_name}.log'
    fh = logging.FileHandler(log_file_path)
    fh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logging.getLogger().addHandler(fh)
    utility.set_device(args.gpu)
    logging.info('Arguments:')
    for k in args.__dict__.keys():
        logging.info(f'    {k}:, {str(args.__dict__[k])}')
    
    dataset_name = args.dataset
    split = args.split
    precompute_size = args.batch_size
    num_works = args.num_works
    images, name_to_idx = compute_vit_features(dataset_name, split, precompute_size, num_works, args.backbone)
    feature_dir = os.path.join('features', dataset_name)
    if args.backbone != 'pretrain':
        feature_dir = os.path.join(feature_dir, args.backbone)
    os.makedirs(feature_dir, exist_ok=True)
    torch.save(images, os.path.join(feature_dir, f'{split}_images.pt'))
    with open(os.path.join(feature_dir, f'{split}_name_to_idx.json'), 'w') as f:
        json.dump(name_to_idx, f)
    logging.info('Precomputation done')
