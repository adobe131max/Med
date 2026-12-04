train-mc-6to7-4k-seq-answer-hint.parquet 和 train-mc-6to7-4k-seq.parquet 都有 teacher_prompt 和 bbox_images，train-mc-6to7-4k-seq-answer-hint.parquet 直接将答案硬编码进了 teacher_prompt

box：使用 train-mc-6to7-4k-seq.parquet 和 teacher_image_key=bbox_images，使用 teacher_prompt
answer-hint-only: 使用 train-mc-6to7-4k-seq.parquet 和 teacher_prompt_mode=answer_hint，不使用数据中的 teacher_prompt，教师输入 = 学生输入 + answer hint + 学生输出
box + answer hint：使用 train-mc-6to7-4k-seq-answer-hint.parquet 和 teacher_image_key=bbox_images，使用 teacher_prompt
