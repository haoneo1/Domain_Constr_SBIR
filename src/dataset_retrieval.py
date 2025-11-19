import os
import glob
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageOps

unseen_classes = [
    "airplane",
    "banana",
    #"bat",
    "cabin",
    "cow",
    "dog",
    "dolphin",
    #"door",

    "giraffe",
    "helicopter",
    "mouse",
    "pear",
    #"parrot",
    "raccoon",
    "rhinoceros",
    #"saw",
    "scissors",
    "seagull",
    "skyscraper",
    "songbird",
    "sword",
    "tree",
    "wheelchair",
    "windmill",
    "window",
]

# unseen_classes = [
#      "airplane",
#      "alarm_clock",
#      "bat",
#      "cabin"
# ]


class Sketchy(torch.utils.data.Dataset):

    def __init__(self, opts, transform, mode='train', used_cat=None, return_orig=False):

        self.opts = opts
        self.transform = transform
        self.return_orig = return_orig

        self.all_categories = os.listdir(os.path.join(self.opts.data_dir, 'sketch'))#获取文件名
        if '.ipynb_checkpoints' in self.all_categories: #清理隐藏文件，有更搞笑的方式
            self.all_categories.remove('.ipynb_checkpoints')
            
        if self.opts.data_split > 0:
            np.random.shuffle(self.all_categories)
            if used_cat is None:
                self.all_categories = self.all_categories[:int(len(self.all_categories)*self.opts.data_split)]
            else:
                self.all_categories = list(set(self.all_categories) - set(used_cat))
        else:
            if mode == 'train':
                self.all_categories = list(set(self.all_categories) - set(unseen_classes))#分割可见集和不可见集
            else:
                self.all_categories = unseen_classes

        # self.all_sketches_path = [] #传递路径
        # self.all_photos_path = {}

        # for category in self.all_categories:
        #     self.all_sketches_path.extend(glob.glob(os.path.join(self.opts.data_dir, 'sketch', category, '*.png')))
        #     self.all_photos_path[category] = glob.glob(os.path.join(self.opts.data_dir, 'photo', category, '*.jpg'))
        '''for domain similarity'''
        self.all_sketches_path = []
        self.all_photos_path = {}
        self.sketches_by_cat = {}  # 新增

        for category in self.all_categories:
            sk_list = glob.glob(os.path.join(self.opts.data_dir, 'sketch', category, '*.png'))
            self.all_sketches_path.extend(sk_list)
            self.all_photos_path[category] = glob.glob(os.path.join(self.opts.data_dir, 'photo', category, '*.jpg'))
            self.sketches_by_cat[category] = sk_list

    def __len__(self):
        return len(self.all_sketches_path)
        
    def __getitem__(self, index):
        filepath = self.all_sketches_path[index]
        category = filepath.split(os.path.sep)[-2]
        filename = os.path.basename(filepath)

        # 负类类别池
        neg_classes = self.all_categories.copy()
        neg_classes.remove(category)

        # —— 你原有的路径采样（保持不变）
        sk_path   = filepath
        img_path_1 = np.random.choice(self.all_photos_path[category])  # 正类 image（可当 img_anchor）
        img_path_2 = np.random.choice(self.all_photos_path[category])  # 正类 image（img_pos）
        neg_path   = np.random.choice(self.all_photos_path[np.random.choice(neg_classes)])  # 负类 image（img_neg）

        # ====== 追加：正/负类草图路径采样 ======
        # 正类草图：同类中尽量不与锚点草图相同
        same_sketches = [p for p in self.sketches_by_cat.get(category, []) if p != sk_path]
        if len(same_sketches) == 0:
            pos_sk_path = sk_path  # 兜底：只有一张草图时复用锚点
        else:
            pos_sk_path = np.random.choice(same_sketches)

        # 负类草图：随机选一个负类，再从其草图里抽一张
        neg_cat = np.random.choice(neg_classes)
        neg_sk_candidates = self.sketches_by_cat.get(neg_cat, [])
        if len(neg_sk_candidates) == 0:
            neg_sk_path = sk_path  # 极端兜底（通常不会触发）
        else:
            neg_sk_path = np.random.choice(neg_sk_candidates)

        # —— 读图并 pad
        sk_data      = ImageOps.pad(Image.open(sk_path).convert('RGB'),      size=(self.opts.max_size, self.opts.max_size))
        img_data_1   = ImageOps.pad(Image.open(img_path_1).convert('RGB'),   size=(self.opts.max_size, self.opts.max_size))
        img_data_2   = ImageOps.pad(Image.open(img_path_2).convert('RGB'),   size=(self.opts.max_size, self.opts.max_size))
        neg_data     = ImageOps.pad(Image.open(neg_path).convert('RGB'),     size=(self.opts.max_size, self.opts.max_size))

        # 新增：正/负类草图图像
        pos_sk_data  = ImageOps.pad(Image.open(pos_sk_path).convert('RGB'),  size=(self.opts.max_size, self.opts.max_size))
        neg_sk_data  = ImageOps.pad(Image.open(neg_sk_path).convert('RGB'),  size=(self.opts.max_size, self.opts.max_size))

        # —— 转张量（保持你的 transform）
        sk_tensor      = self.transform(sk_data)       # 你原有的锚点草图 → 同时可视为 sk_anchor_tensor
        img_tensor_1   = self.transform(img_data_1)    # 你原有的 img_anchor_tensor
        img_tensor_2   = self.transform(img_data_2)    # 你原有的 img_pos_tensor
        neg_tensor     = self.transform(neg_data)      # 你原有的 img_neg_tensor

        # 新增两个草图张量（仅这两个是新增需求）
        sk_pos_tensor  = self.transform(pos_sk_data)   # 正类草图
        sk_neg_tensor  = self.transform(neg_sk_data)   # 负类草图

        if self.return_orig:
            # 【保持原有 9 个返回值完全不变】，仅在末尾追加 (sk_neg_tensor, sk_pos_tensor)
            return (
                sk_tensor, img_tensor_1,  neg_tensor, category, img_tensor_2, sk_neg_tensor, sk_pos_tensor, 
                 filename,
                sk_data,   img_data_1,   neg_data, 
            )
        else:
            # 【保持原有 6 个返回值完全不变】，仅在末尾追加 (sk_neg_tensor, sk_pos_tensor)
            return (
                sk_tensor, img_tensor_1,  neg_tensor, category, img_tensor_2, sk_neg_tensor, sk_pos_tensor, filename,
                
            )
  
    @staticmethod
    def data_transform(opts):
        dataset_transforms = transforms.Compose([
            transforms.Resize((opts.max_size, opts.max_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return dataset_transforms


if __name__ == '__main__':
    from experiments.options import opts
    import tqdm

    dataset_transforms = Sketchy.data_transform(opts)
    dataset_train = Sketchy(opts, dataset_transforms, mode='train', return_orig=True)
    dataset_val = Sketchy(opts, dataset_transforms, mode='val', used_cat=dataset_train.all_categories, return_orig=True)

    idx = 0
    for data in tqdm.tqdm(dataset_val):
        continue
        (sk_tensor, img_tensor, neg_tensor, filename,
            sk_data, img_data, neg_data) = data

        canvas = Image.new('RGB', (224*3, 224))
        offset = 0
        for im in [sk_data, img_data, neg_data]:
            canvas.paste(im, (offset, 0))
            offset += im.size[0]
        canvas.save('output/%d.jpg'%idx)
        idx += 1
