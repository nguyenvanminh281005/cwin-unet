check thêm cho tôi về các args dư thừa, không cần thiết ví dụ như chỗ --model lúc trước người ta để là unnetlayer7 thì tôi cũng không biết là để làm gì, tại vì bên dưới vẫn có cái args layers 7 rồi, thì tôi nghĩ có thể xem xét bỏ đi cái --model, rồi --note tôi cũng không cần lắm, rồi cái --grad_clip thì làm gì, mấy cái này nữa, kiểm tra logic và tính cần thiết lại hết đi 

    --transformer_init_bias 0.35 \
    --positional_init_scale 0.12 \
    --pareto_weight_dice 0.5 \
    --pareto_weight_complexity 0.35 \
    --pareto_weight_connection 0.15 \
    --pareto_scalarization "augmented_tchebycheff" \
    --diversity_loss_type "entropy" \
    --transformer_type "swin" \
    --window_size 7 \
    --num_encoder_layers 4 \
    --gumbel_temperature 1.0 \
    --gumbel_anneal \
    --gumbel_temp_min 0.3