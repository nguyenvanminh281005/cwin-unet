from collections import namedtuple

# Define Genotype with support for switchable transformers (deformable, swin, both)
# transformer_type: 'deformable' (KSTM), 'swin', or 'both'
# window_size: window size for Swin Transformer (default: 7)
# num_encoder_layers: number of transformer encoder layers (default: 6)
# transformer_configs: per-connection transformer config (d_model, n_head, d_ff, expansion)
class Genotype(namedtuple('Genotype', 'normal_down normal_down_concat normal_up normal_up_concat normal_normal normal_normal_concat transformer_connections transformer_configs transformer_type window_size num_encoder_layers')):
    __slots__ = ()
    
    def __new__(cls, normal_down, normal_down_concat, normal_up, normal_up_concat, 
                normal_normal, normal_normal_concat, transformer_connections=None,
                transformer_configs=None, transformer_type='deformable',
                window_size=7, num_encoder_layers=6):
        if transformer_connections is None:
            transformer_connections = []
        if transformer_configs is None:
            transformer_configs = {}
        return super(Genotype, cls).__new__(cls, normal_down, normal_down_concat, normal_up, 
                                            normal_up_concat, normal_normal, normal_normal_concat, 
                                            transformer_connections, transformer_configs,
                                            transformer_type, window_size, num_encoder_layers)
    
    def get_transformer_info(self):
        """Return a string describing the transformer configuration"""
        if not self.transformer_connections:
            return "No transformers"
        trans_type = getattr(self, 'transformer_type', 'deformable')
        window = getattr(self, 'window_size', 7)
        layers = getattr(self, 'num_encoder_layers', 6)
        configs = getattr(self, 'transformer_configs', {})
        config_note = f", configs={len(configs)}" if configs else ""
        if trans_type == 'swin':
            return f"Swin Transformer (window={window}, layers={layers}, connections={self.transformer_connections}{config_note})"
        elif trans_type == 'both':
            return f"Both Transformers (window={window}, layers={layers}, connections={self.transformer_connections}{config_note})"
        else:
            return f"Deformable/KSTM Transformer (layers={layers}, connections={self.transformer_connections}{config_note})"

# Helper function to create old genotypes without transformer_connections (kept for backward compat)
def create_legacy_genotype(normal_down, normal_down_concat, normal_up, normal_up_concat, 
                          normal_normal, normal_normal_concat):
    """Create genotype with default empty transformer connections for backward compatibility"""
    return Genotype(
        normal_down=normal_down,
        normal_down_concat=normal_down_concat,
        normal_up=normal_up,
        normal_up_concat=normal_up_concat,
        normal_normal=normal_normal,
        normal_normal_concat=normal_normal_concat,
        transformer_connections=[],
        transformer_configs={},
    )

CellLinkDownPos = [
    'max_pool',
    'down_cweight',
    'down_dil_conv',
    'down_dep_conv',
    'down_conv',
    'down_mbconv',
]

CellLinkUpPos = [
    'up_cweight',
    'up_dep_conv',
    'up_conv',
    'up_dil_conv',
    'up_mbconv',
]

CellPos = [
    'none',
    'identity',
    'cweight',
    'dil_conv',
    'dep_conv',
    'conv',
    'mbconv',
    'lfe_block',
]

cvc = Genotype(
    normal_down=[('down_cweight', 0), ('down_conv', 1), ('max_pool', 0), ('down_dep_conv', 1), ('down_cweight', 0), ('max_pool', 1), ('max_pool', 0), ('down_dil_conv', 1)],
    normal_down_concat=range(2, 6),
    normal_up=[('up_dep_conv', 0), ('up_mbconv', 1), ('up_mbconv', 0), ('up_mbconv', 1), ('up_mbconv', 0), ('up_dep_conv', 1), ('up_dep_conv', 0), ('up_dep_conv', 1)],
    normal_up_concat=range(2, 6),
    normal_normal=[('mbconv', 0), ('identity', 1), ('identity', 0), ('identity', 1), ('none', 0), ('cweight', 1), ('none', 0), ('none', 1)],
    normal_normal_concat=range(2, 6),
    transformer_connections=[1, 2],
    transformer_configs={0: {'d_model': 256, 'n_head': 8, 'd_ff': 1024, 'expansion': 4}, 1: {'d_model': 32, 'n_head': 2, 'd_ff': 64, 'expansion': 2}, 2: {'d_model': 32, 'n_head': 2, 'd_ff': 64, 'expansion': 2}},
    transformer_type='swin',
    window_size=7,
    num_encoder_layers=4
)