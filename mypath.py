class Path(object):
    @staticmethod
    def db_root_dir(dataset):
        if dataset == 'pascal':
            return '/home/huayu/DeepLabv3+/datasets/VOCdevkit/VOC2012/'  # folder that contains JPEGImages/.
        elif dataset == 'sbd':
            return '/home/huayu/DeepLabv3+/datasets/benchmark_RELEASE/'  # folder that contains dataset/.
        elif dataset == 'cityscapes':
            return '/home/huayu/DeepLabv3+/datasets/cityscapes/'     # folder that contains leftImg8bit/.
        elif dataset == 'coco':
            return '/home/huayu/DeepLabv3+/datasets/coco/'
        else:
            print('Dataset {} not available.'.format(dataset))
            raise NotImplementedError
