from torch.nn import init
import argparse
import os
import sys

# Add the project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cwin.nas_model.hybrid_cnn_trans import (
    HybridCnnTransformer,
    TRANSFORMER_CONFIG_CHOICES,
)


def init_weights(net, init_type='kaiming', gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if classname!="NoneType":
            if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    init.orthogonal_(m.weight.data, gain=gain)
                else:
                    raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
                if hasattr(m, 'bias') and m.bias is not None:
                    init.constant_(m.bias.data, 0.0)
            # elif classname.find('BatchNorm2d') != -1:
            #     init.normal_(m.weight.data, 1.0, gain)
            #     init.constant_(m.bias.data, 0.0)
    print('initialize network with %s' % init_type)
    net.apply(init_func)


def get_models(args, switches_normal=None, switches_down=None, switches_up=None, switches_transformer=None,
               early_fix_arch=False, gen_max_child_flag=False, random_sample=False):
    """
    Build the HybridCnnTransformer search model directly from args.

    The model is fully determined by:
      --layers            : number of U-Net levels
      --transformer_type  : 'swin' | 'deformable' | 'both'
      --window_size       : Swin window size
      --num_encoder_layers: transformer encoder depth
      --cnn_only          : ablation flag

    args.model is derived in train.py (e.g. 'cwin7layers') and used only for
    logging / directory naming; it no longer controls which class is instantiated.
    """
    input_c = getattr(args, 'input_c', getattr(args, 'in_channels', getattr(args, 'im_ch', 3)))
    num_classes = getattr(args, 'num_classes', getattr(args, 'num_class', getattr(args, 'nclass', 1)))
    meta_node_num = getattr(args, 'meta_node_num', getattr(args, 'middle_nodes', 4))
    init_channel = getattr(args, 'init_channel', getattr(args, 'init_channels', 16))

    # Initialize switches if not provided
    if switches_normal is None or switches_down is None or switches_up is None:
        try:
            from cwin.genotypes import CellPos, CellLinkDownPos, CellLinkUpPos
        except ImportError:
            from genotypes import CellPos, CellLinkDownPos, CellLinkUpPos
        nums_mixop = sum([2 + i for i in range(meta_node_num)])
        if switches_normal is None:
            switches_normal = [[True] * len(CellPos) for _ in range(nums_mixop)]
        if switches_down is None:
            switches_down = [[True] * len(CellLinkDownPos) for _ in range(nums_mixop)]
        if switches_up is None:
            switches_up = [[True] * len(CellLinkUpPos) for _ in range(nums_mixop)]

    model = HybridCnnTransformer(
        input_c=input_c,
        c=init_channel,
        num_classes=num_classes,
        meta_node_num=meta_node_num,
        layers=getattr(args, 'layers', 7),
        dp=getattr(args, 'dropout_prob', getattr(args, 'dropout', 0)),
        use_sharing=getattr(args, 'use_sharing', True),
        double_down_channel=getattr(args, 'double_down_channel', True),
        use_softmax_head=getattr(args, 'use_softmax_head', False),
        switches_normal=switches_normal,
        switches_down=switches_down,
        switches_up=switches_up,
        early_fix_arch=early_fix_arch,
        gen_max_child_flag=gen_max_child_flag,
        random_sample=random_sample,
        transformer_type=getattr(args, 'transformer_type', 'deformable'),
        window_size=getattr(args, 'window_size', 7),
        num_encoder_layers=getattr(args, 'num_encoder_layers', 6),
        cnn_only=getattr(args, 'cnn_only', False),
    )

    init_weight_type = getattr(args, 'init_weight_type', 'kaiming')
    init_weights(model, init_weight_type)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.num_classes = 1
    args.input_c = 3
    args.init_channel = 16
    args.meta_node_num = 4
    args.layers = 7
    args.init_weight_type = "kaiming"
    args.model = "cwin7layers"
    model = get_models(args)
    print(model)