# Student data

In this directory we keep data, which we need for our pretraining experiment. Notably, all data in this directory comes from
our embedding-based filtering approach, which includes the embeddings, our manually selected gold examples, and the
similarity distribution of each dataset. Note that the embeddings are not uploaded to GitHub, as they are too large, but they
can easily be rebuilt via `student_code/pretraining_experiments/embed_training_data.py`.
