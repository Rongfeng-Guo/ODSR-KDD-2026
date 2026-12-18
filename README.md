# ODSR 

## Data


Recommended layout:
- ./dataset/douban-book/
- ./dataset/epinions/
- ./dataset/yelp2018/


## Checkpoints

Default behavior is evaluation from checkpoint (no training).
The default checkpoint file prefers capitalized names:

- douban-book -> checkpoints/Douban-Book.pth
- epinions    -> checkpoints/Epinions.pth
- yelp2018    -> checkpoints/Yelp2018.pth

You can override with `--ckpt path/to/file.pth`.


## Run

Douban-Book:
- python main.py --dataset douban-book

Epinions:
- python main.py --dataset epinions

Yelp2018:
- python main.py --dataset yelp2018


## Train

Add `--train` to retrain and overwrite the default checkpoint for that dataset:

- python main.py --dataset douban-book --train
- python main.py --dataset epinions --train
- python main.py --dataset yelp2018 --train

Notes:
- training uses early stopping with evaluation every `eval_interval`
- checkpoint saved is the best monitored metric (default: recall@20)




## Known differences between the paper and this code

The following points differ from the paper text. They are listed here for transparency; the code is unchanged. Maintainers: please correct or remove anything that is not intended.

1. **User<-item message is not degree-normalised (paper Eq. 6).** `ODSR.py` computes `m_u_item = dropout(torch.sparse.mm(adj_ui, h_i))` (line 49), where `adj_ui` is a binary user x item matrix (`common.py`, `GraphData`). The user message is therefore a plain sum of neighbour item embeddings. The item<-user side uses the symmetrically normalised `norm_adj`.
2. **Regulariser (paper Eq. 20).** The paper writes `lambda_reg * ||Theta||_2^2` and tunes `lambda_reg` in {1e-5, 1e-4, 1e-3, 1e-2}. The code uses `reg * (u_e.norm(2) + p_e.norm(2) + n_e.norm(2))` (`ODSR.py`, line 164), the non-squared norm of the batch embedding matrices, and the configs in `main.py` (lines 31-33) set `reg=0.00`, so the term is inactive (and 0 is not in the stated grid).
3. **Layer pooling (paper Eq. 18).** `alphas` is initialised to ones and trained with the same optimiser and learning rate as the embeddings (`ODSR.py`, lines 116 and 152). The paper does not state the initialisation or the learning rate.
