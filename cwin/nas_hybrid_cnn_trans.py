import os
import sys

# Add directory and parent directory to sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_current_dir)
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from cwin.operations import *
    from cwin.genotypes import *
    from cwin.nas_model.Kp_Trans.position_encoding import build_position_encoding
    from cwin.nas_model.Kp_Trans.DeformableTrans import DeformableTransformer
    from cwin.nas_model.Kp_Trans.SwinTransformer import SwinTransformerWrapper
except ImportError:
    from operations import *
    from genotypes import *
    from nas_model.Kp_Trans.position_encoding import build_position_encoding
    from nas_model.Kp_Trans.DeformableTrans import DeformableTransformer
    from nas_model.Kp_Trans.SwinTransformer import SwinTransformerWrapper


class BuildCell(nn.Module):
    def __init__(self, genotype, c_prev_prev, c_prev, c, cell_type, dp=0):
        super(BuildCell, self).__init__()
        self.c_prev_prev = c_prev_prev
        self.c_prev = c_prev
        self.c = c
        self.dropout_prob = dp
        self.genotype = genotype
        self.cell_type = cell_type

        # Preprocessing of previous-previous and previous feature maps
        if c_prev_prev != -1:
            self.preprocess0 = ConvOps(c_prev_prev, c, kernel_size=1, affine=True, ops_order='act_weight_norm')
        else:
            self.preprocess0 = None
        self.preprocess1 = ConvOps(c_prev, c, kernel_size=1, affine=True, ops_order='act_weight_norm')

        # Cell operation lists and concatenation indices according to cell type
        if cell_type == "normal_normal":
            self.op_names, self.idxs = zip(*genotype.normal_normal)
            self.concat = genotype.normal_normal_concat
        elif cell_type == "normal_down":
            self.op_names, self.idxs = zip(*genotype.normal_down)
            self.concat = genotype.normal_down_concat
        else:
            self.op_names, self.idxs = zip(*genotype.normal_up)
            self.concat = genotype.normal_up_concat
        self._compile()

    def _compile(self):
        assert len(self.op_names) == len(self.idxs)
        self.num_meta_node = len(self.op_names) // 2
        self.ops = nn.ModuleList()
        default_stride = 2 if self.cell_type == "normal_down" else 1

        for name, index in zip(self.op_names, self.idxs):
            op = OPS[name](self.c, default_stride, affine=True, dp=self.dropout_prob)
            self.ops.append(op)

    def forward(self, s0, s1):
        if s0 is None:
            assert self.preprocess0 is None, "s0 is None but preprocess0 is not None!"
            s1 = self.preprocess1(s1)
        else:
            s0 = self.preprocess0(s0)
            s1 = self.preprocess1(s1)

        states = [s0, s1]
        for i in range(self.num_meta_node):
            h1 = states[self.idxs[2 * i]]
            h2 = states[self.idxs[2 * i + 1]]
            op1 = self.ops[2 * i]
            op2 = self.ops[2 * i + 1]

            if h1 is None and h2 is None:
                raise ValueError("h1 and h2 cannot be None simultaneously")

            if h1 is not None and h2 is not None:
                h1 = op1(h1)
                h2 = op2(h2)
                if h1.size() != h2.size():
                    _, _, height1, width1 = h1.size()
                    _, _, height2, width2 = h2.size()
                    if height1 > height2 or width1 > width2:
                        h2 = F.interpolate(h2, size=(height1, width1), mode='bilinear', align_corners=False)
                    else:
                        h1 = F.interpolate(h1, size=(height2, width2), mode='bilinear', align_corners=False)
                s = h1 + h2
            elif h1 is not None:
                s = op1(h1)
            else:
                s = op2(h2)
            states.append(s)

        # Concatenate designated intermediate states after matching dimensions
        states_to_concat = [states[i] for i in self.concat]
        h_max = max(ss.size(2) for ss in states_to_concat if ss is not None)
        w_max = max(ss.size(3) for ss in states_to_concat if ss is not None)
        states_to_concat = [
            F.interpolate(ss, (h_max, w_max), mode='bilinear', align_corners=False)
            if (ss.size(2) != h_max or ss.size(3) != w_max) else ss
            for ss in states_to_concat
        ]
        return torch.cat(states_to_concat, dim=1)



class BuildSinglePthPrune_l7(nn.Module):
    def __init__(self, genotype, input_c=3, c=16, num_classes=1, meta_node_num=4, layers=7, dp=0,
                 use_sharing=True, double_down_channel=True, aux=False,
                 transformer_type='deformable', window_size=7, num_encoder_layers=6,
                 transformer_configs=None):
        """
        Args:
            genotype: Architecture genotype from NAS search
            input_c: Input channels
            c: Initial channels
            num_classes: Number of output classes
            meta_node_num: Number of meta nodes
            layers: Number of layers
            dp: Dropout probability
            use_sharing: Whether to use weight sharing
            double_down_channel: Whether to double channels when downsampling
            aux: Whether to use auxiliary outputs
            transformer_type: Type of transformer - 'deformable', 'swin', or 'both'
            window_size: Window size for Swin Transformer (only used when transformer_type='swin' or 'both')
            num_encoder_layers: Number of transformer encoder layers
            transformer_configs: Optional dict of per-connection transformer configs (n_head, d_ff)
        """
        super(BuildSinglePthPrune_l7, self).__init__()
        self.dropout_prob = dp
        self.input_c = input_c
        self.num_class = num_classes
        self.meta_node_num = meta_node_num
        self.layers = layers
        self.use_sharing = use_sharing
        self.double_down_channel = double_down_channel
        self.depth = (self.layers + 1) // 2
        self.c_prev_prev = 32
        self.c_prev = 64
        self.transformer_configs = transformer_configs or {}
        
        # Transformer type configuration - prefer genotype values over parameters
        # This ensures the retrained model uses the same transformer type found during NAS
        self.transformer_type = getattr(genotype, 'transformer_type', transformer_type)
        self.window_size = getattr(genotype, 'window_size', window_size)
        self.num_encoder_layers = getattr(genotype, 'num_encoder_layers', num_encoder_layers)
        
        print(f"Building pruned model with transformer_type='{self.transformer_type}', "
              f"window_size={self.window_size}, num_encoder_layers={self.num_encoder_layers}")


        # 3-->32
        self.stem0 = ConvOps(input_c,self.c_prev_prev , kernel_size=3,stride=1,ops_order='weight_norm_act')
        # 32-->64
        self.stem1 = ConvOps(self.c_prev_prev,self.c_prev , kernel_size=3,  stride=2, ops_order='weight_norm_act')



        init_channel = c
        if self.double_down_channel:
            self.layers_channel = [self.meta_node_num * init_channel * pow(2, i) for i in range(0, self.depth)]
            self.cell_channels = [init_channel * pow(2, i) for i in range(0, self.depth)]
        else:
            self.layers_channel = [self.meta_node_num * init_channel for i in range(0, self.depth)]
            self.cell_channels = [init_channel for i in range(0, self.depth)]


        for i in range(1, self.layers):
            if i == 1:
                self.cell_1_1 = BuildCell(genotype,
                                     -1, self.c_prev, self.cell_channels[1],
                                     cell_type="normal_down", dp=self.dropout_prob)

            elif i == 2:
                self.cell_2_0_0 = BuildCell(genotype,
                                       -1, self.c_prev, self.cell_channels[0],
                                       cell_type="normal_normal", dp=self.dropout_prob)
                self.cell_2_0_1 = BuildCell(genotype,
                                       self.c_prev, self.layers_channel[1], self.cell_channels[0],
                                       cell_type="normal_up", dp=self.dropout_prob)

                self.cell_2_2 = BuildCell(genotype,
                                     -1, self.layers_channel[1], self.cell_channels[2],
                                     cell_type="normal_down", dp=self.dropout_prob)

            elif i == 3:

                self.cell_3_1_0 = BuildCell(genotype,
                                       self.layers_channel[1], self.layers_channel[0], self.cell_channels[1],
                                       cell_type="normal_down", dp=self.dropout_prob)

                self.cell_3_1_1 = BuildCell(genotype,
                                       -1, self.layers_channel[1], self.cell_channels[1],
                                       cell_type="normal_normal", dp=self.dropout_prob)

                self.cell_3_1_2 = BuildCell(genotype,
                                       self.layers_channel[1], self.layers_channel[2], self.cell_channels[1],
                                       cell_type="normal_up", dp=self.dropout_prob)

                self.cell_3_3 = BuildCell(genotype,
                                     -1, self.layers_channel[2], self.cell_channels[3],
                                     cell_type="normal_down", dp=self.dropout_prob)

            elif i == 4:
                self.cell_4_0_0 = BuildCell(genotype,
                                        self.c_prev, self.layers_channel[0], self.cell_channels[0],
                                       cell_type="normal_normal", dp=self.dropout_prob)

                self.cell_4_0_1 = BuildCell(genotype,
                                       self.layers_channel[0], self.layers_channel[1], self.cell_channels[0],
                                       cell_type="normal_up", dp=self.dropout_prob)

                self.cell_4_2_0 = BuildCell(genotype,
                                       self.layers_channel[2], self.layers_channel[1], self.cell_channels[2],
                                       cell_type="normal_down", dp=self.dropout_prob)

                self.cell_4_2_1 = BuildCell(genotype,
                                       -1, self.layers_channel[2], self.cell_channels[2],
                                       cell_type="normal_normal", dp=self.dropout_prob)

                self.cell_4_2_2 = BuildCell(genotype,
                                       self.layers_channel[2], self.layers_channel[3], self.cell_channels[2],
                                       cell_type="normal_up", dp=self.dropout_prob)

            elif i == 5:

                self.cell_5_1_0 = BuildCell(genotype,
                                       self.layers_channel[1], self.layers_channel[0], self.cell_channels[1],
                                       cell_type="normal_down", dp=self.dropout_prob)

                self.cell_5_1_1 = BuildCell(genotype,
                                       self.layers_channel[1], self.layers_channel[1], self.cell_channels[1],
                                       cell_type="normal_normal", dp=self.dropout_prob)

                self.cell_5_1_2 = BuildCell(genotype,
                                       self.layers_channel[1], self.layers_channel[2], self.cell_channels[1],
                                       cell_type="normal_up", dp=self.dropout_prob)


            elif i == 6:
                self.cell_6_0_0 = BuildCell(genotype,
                                       self.layers_channel[0], self.layers_channel[0], self.cell_channels[0],
                                       cell_type="normal_normal", dp=self.dropout_prob)

                self.cell_6_0_1 = BuildCell(genotype,
                                       self.layers_channel[0], self.layers_channel[1], self.cell_channels[0],
                                       cell_type="normal_up", dp=self.dropout_prob)

        # transformer block - only create transformers specified in genotype.transformer_connections
        # Check if genotype has transformer_connections attribute
        raw_transformer_connections = getattr(genotype, 'transformer_connections', [])
        
        # Parse transformer_connections - can be list of indices or list of dicts
        self.transformer_connections = []
        self.transformer_connection_types = {}  # Store transformer type per connection
        
        for conn in raw_transformer_connections:
            if isinstance(conn, dict):
                # New format: {'connection_idx': 0, 'enabled': True, 'transformer_type': 'swin', ...}
                if conn.get('enabled', True):
                    conn_idx = conn['connection_idx']
                    self.transformer_connections.append(conn_idx)
                    self.transformer_connection_types[conn_idx] = conn.get('transformer_type', self.transformer_type)
            else:
                # Old format: just indices [0, 1, 2]
                self.transformer_connections.append(conn)
                self.transformer_connection_types[conn] = self.transformer_type
        
        print(f"Active transformer connections: {self.transformer_connections}")
        print(f"Transformer types per connection: {self.transformer_connection_types}")
        
        # Helper function to create appropriate transformer based on type
        def create_transformer(d_model, dim_feedforward, nhead=4, conn_idx=None):
            """Create transformer using the per-connection internal d_model."""
            # Use per-connection type if available, otherwise use global type
            trans_type = self.transformer_connection_types.get(conn_idx, self.transformer_type)
            
            if trans_type == 'swin':
                return SwinTransformerWrapper(
                    d_model=d_model,
                    dim_feedforward=dim_feedforward,
                    dropout=0.1,
                    nhead=nhead,
                    num_encoder_layers=self.num_encoder_layers,
                    window_size=self.window_size,
                    num_feature_levels=1
                )
            else:  # 'deformable' or 'both' (defaults to deformable for retraining)
                return DeformableTransformer(
                    d_model=d_model,
                    dim_feedforward=dim_feedforward,
                    dropout=0.1,
                    activation='gelu',
                    num_feature_levels=1,
                    nhead=nhead,
                    num_encoder_layers=self.num_encoder_layers,
                    enc_n_points=4
                )

        def get_transformer_settings(conn_idx, default_d_model, default_d_ff, default_nhead):
            """Return internal transformer settings exported by NAS, falling back to scale defaults."""
            cfg = self.transformer_configs.get(conn_idx, {}) if conn_idx is not None else {}
            d_model = int(cfg.get('d_model', default_d_model))
            dim_feedforward = int(cfg.get('d_ff', default_d_ff))
            nhead = int(cfg.get('n_head', default_nhead))

            if d_model % nhead != 0:
                print(
                    f"Warning: transformer config d_model={d_model} is not divisible by "
                    f"n_head={nhead} for connection {conn_idx}. Using default n_head={default_nhead}."
                )
                nhead = default_nhead

            return d_model, dim_feedforward, nhead

        def make_projection(in_channels, out_channels):
            if int(in_channels) == int(out_channels):
                return nn.Identity()
            return nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Setup transformer connections (0: stem1->6_0, 1: 1_1->5_1, 2: 2_2->4_2)
        conn_specs = [
            (0, 64, 256, 4),
            (1, 128, 512, 4),
            (2, 256, 1024, 4),
        ]
        for conn_idx, default_d_model, default_d_ff, default_nhead in conn_specs:
            if conn_idx in self.transformer_connections:
                d_m, d_ff, nh = get_transformer_settings(conn_idx, default_d_model, default_d_ff, default_nhead)
                in_proj = make_projection(default_d_model, d_m)
                out_proj = make_projection(d_m, default_d_model)
                pos_emb = build_position_encoding(mode='v2', hidden_dim=d_m)
                trans = create_transformer(d_model=d_m, dim_feedforward=d_ff, nhead=nh, conn_idx=conn_idx)
            else:
                in_proj = None
                out_proj = None
                pos_emb = None
                trans = None
            setattr(self, f"input_projection_{conn_idx}", in_proj)
            setattr(self, f"output_projection_{conn_idx}", out_proj)
            setattr(self, f"position_embed_{conn_idx}", pos_emb)
            setattr(self, f"encoder_Detrans_{conn_idx}", trans)


        self.cell_2_0_output = ConvOps(self.layers_channel[0], num_classes, kernel_size=1, dropout_rate=0.1,
                                       ops_order='weight')
        self.cell_4_0_output = ConvOps(self.layers_channel[0], num_classes, kernel_size=1, dropout_rate=0.1,
                                       ops_order='weight')
        self.cell_6_0_output = ConvOps(self.layers_channel[0], num_classes, kernel_size=1, dropout_rate=0.1,
                                       ops_order='weight')

        self._init_weight_parameters()

    def _init_weight_parameters(self):
        for name, module in self.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                nn.init.kaiming_normal_(module.weight.data, a=0, mode='fan_in')
            if isinstance(module,nn.BatchNorm2d) or isinstance(module,nn.GroupNorm):
                nn.init.normal_(module.weight.data, 1.0, 0.02)
                nn.init.constant_(module.bias.data, 0.0)

    def _safe_add(self, *tensors):
        """Add tensors safely by resizing them to match spatial dimensions."""
        # Filter out None tensors
        tensors = [t for t in tensors if t is not None]
        if len(tensors) == 0:
            return None
        if len(tensors) == 1:
            return tensors[0]
        
        # Find target size (use first tensor's size as reference)
        _, _, h_ref, w_ref = tensors[0].size()
        
        result = tensors[0]
        for t in tensors[1:]:
            _, _, h, w = t.size()
            if h != h_ref or w != w_ref:
                t = F.interpolate(t, size=(h_ref, w_ref), mode='bilinear', align_corners=False)
            result = result + t
        return result

    def _transform_skip(self, feature_map, position_embed, transformer_block,
                        input_projection=None, output_projection=None):
        """Apply transformer on encoder feature before fusing into decoder skip path."""
        if transformer_block is None or position_embed is None:
            return feature_map

        projected = input_projection(feature_map) if input_projection is not None else feature_map
        batch_size, _, height, width = projected.shape
        x_fea = [projected]
        x_posemb = [position_embed(projected)]
        masks = [torch.zeros((batch_size, height, width), dtype=torch.bool, device=projected.device)]
        x_trans = transformer_block(x_fea, masks, x_posemb)
        transformed = x_trans[:, :height * width, :].transpose(-1, -2).view(projected.shape)
        if output_projection is not None:
            transformed = output_projection(transformed)
        return transformed

    def forward(self, input):
        '''
        :param input:
        :return:
        '''
        _, _, h, w = input.size()
        # layer 0
        self.stem0_f = self.stem0(input)
        self.stem1_f = self.stem1(self.stem0_f)

        # Keep encoder features explicitly; transformed skip tensors are fused at decoder stages.
        self.cell_0 = self.stem1_f
        trans_skip_0 = self._transform_skip(
            self.stem1_f, self.position_embed_0, self.encoder_Detrans_0,
            self.input_projection_0, self.output_projection_0)


        # layer 1
        self.cell_1_1_f = self.cell_1_1(None, self.stem1_f)

        self.cell_1 = self.cell_1_1_f
        trans_skip_1 = self._transform_skip(
            self.cell_1_1_f, self.position_embed_1, self.encoder_Detrans_1,
            self.input_projection_1, self.output_projection_1)

        # layer 2
        self.cell_2_0_f = self._safe_add(self.cell_2_0_0(None, self.stem1_f),
                                         self.cell_2_0_1(self.stem1_f, self.cell_1_1_f))

        self.cell_2_2_f = self.cell_2_2(None, self.cell_1_1_f)
        
        self.cell_2 = self.cell_2_2_f
        trans_skip_2 = self._transform_skip(
            self.cell_2_2_f, self.position_embed_2, self.encoder_Detrans_2,
            self.input_projection_2, self.output_projection_2)
        # layer 3

        self.cell_3_1_f = self._safe_add(
            self._safe_add(self.cell_3_1_0(self.cell_1_1_f, self.cell_2_0_f),
                           self.cell_3_1_1(None, self.cell_1_1_f)),
            self.cell_3_1_2(self.cell_1_1_f, self.cell_2_2_f))

        self.cell_3_3_f = self.cell_3_3(None, self.cell_2_2_f)

        # layer 4
        self.cell_4_0_f = self._safe_add(self.cell_4_0_0(self.stem1_f, self.cell_2_0_f),
                                         self.cell_4_0_1(self.cell_2_0_f, self.cell_3_1_f))

        self.cell_4_2_f = self._safe_add(
            self._safe_add(
                self._safe_add(self.cell_4_2_0(self.cell_2_2_f, self.cell_3_1_f),
                               self.cell_4_2_1(None, self.cell_2_2_f)),
                self.cell_4_2_2(self.cell_2_2_f, self.cell_3_3_f)),
            trans_skip_2)

        # layer 5

        self.cell_5_1_f = self._safe_add(
            self._safe_add(
                self._safe_add(self.cell_5_1_0(self.cell_3_1_f, self.cell_4_0_f),
                               self.cell_5_1_1(self.cell_1_1_f, self.cell_3_1_f)),
                self.cell_5_1_2(self.cell_3_1_f, self.cell_4_2_f)),
            trans_skip_1)

        # layer 6
        self.cell_6_0_f = self._safe_add(
            self._safe_add(self.cell_6_0_0(self.cell_2_0_f, self.cell_4_0_f),
                           self.cell_6_0_1(self.cell_4_0_f, self.cell_5_1_f)),
            trans_skip_0)

        self.output_2_0=self.cell_2_0_output(self.cell_2_0_f)
        self.ouput_4_0 = self.cell_4_0_output(self.cell_4_0_f)
        self.ouput_6_0 = self.cell_6_0_output(self.cell_6_0_f)
        self.output_2_0=F.interpolate(self.output_2_0, size=(h, w), mode='bilinear', align_corners=True)
        self.ouput_4_0 = F.interpolate(self.ouput_4_0, size=(h, w), mode='bilinear', align_corners=True)
        self.ouput_6_0 = F.interpolate(self.ouput_6_0, size=(h, w), mode='bilinear', align_corners=True)

        return [self.output_2_0,self.ouput_4_0, self.ouput_6_0]
