# Recommendation Engine

A multi-paradigm recommendation system implementing collaborative filtering (user-based, item-based, matrix factorization), two-tower neural retrieval, session-based sequential recommendation with GRU4Rec, and a full evaluation suite with ranking metrics. Handles both explicit ratings and implicit feedback.

## Theory & Background

### Collaborative Filtering

The simplest way to recommend something: find people with similar taste and suggest what they liked. Collaborative filtering predicts a user's preferences from the collective behavior of all users. The core assumption is that users who agreed in the past will agree in the future. There are two classical approaches, each with different strengths.

**User-based CF** finds users similar to the target user and aggregates their ratings. If you and I both loved the same ten movies, and I loved an eleventh movie you haven't seen, that's a strong signal. The predicted rating for user $u$ on item $i$ is:

```math
\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in \mathcal{N}(u)} \text{sim}(u, v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in \mathcal{N}(u)} |\text{sim}(u, v)|}
```

Here $\mathcal{N}(u)$ is the set of $k$-nearest neighbors of user $u$, $\bar{r}_u$ is user $u$'s mean rating, and similarity is typically cosine or Pearson correlation over the rating vectors. The subtraction of $\bar{r}_v$ normalizes for the fact that some users rate everything high and others rate everything low.

**Item-based CF** is analogous but computes similarity between items rather than users. It tends to be more stable in production since item profiles change less frequently than user profiles, and it scales better when there are far more users than items.

### Matrix Factorization

User-based and item-based CF work directly with the raw rating matrix, which is extremely sparse (most users rate a tiny fraction of items). Matrix factorization addresses this by learning a compressed representation. The idea: decompose the sparse user-item rating matrix $\mathbf{R} \in \mathbb{R}^{m \times n}$ into two low-rank matrices:

```math
\mathbf{R} \approx \mathbf{P} \mathbf{Q}^T, \quad \mathbf{P} \in \mathbb{R}^{m \times k}, \; \mathbf{Q} \in \mathbb{R}^{n \times k}
```

Each user $u$ gets a latent vector $\mathbf{p}_u \in \mathbb{R}^k$ and each item $i$ gets a latent vector $\mathbf{q}_i \in \mathbb{R}^k$. These vectors capture hidden factors — maybe one dimension corresponds to "how much action is in this movie" and another to "how artsy it is." The predicted rating is the dot product plus biases that account for user generosity and item popularity:

```math
\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i
```

where $\mu$ is the global mean rating, $b_u$ is the user bias, and $b_i$ is the item bias. Training minimizes regularized squared error over observed ratings:

```math
\mathcal{L} = \sum_{(u,i) \in \mathcal{O}} (r_{ui} - \hat{r}_{ui})^2 + \lambda \left(\|\mathbf{p}_u\|^2 + \|\mathbf{q}_i\|^2 + b_u^2 + b_i^2\right)
```

The regularization term $\lambda$ prevents overfitting to the sparse observed entries. This is the SVD++ formulation from Koren et al. (2009), optimized via alternating least squares (ALS) or stochastic gradient descent (SGD).

### Two-Tower Neural Retrieval

For large-scale implicit feedback (clicks, views, purchases), you need a different approach. There are no explicit ratings — only signals that a user interacted with an item. The two-tower architecture encodes users and items into a shared embedding space with separate neural networks:

```math
\text{score}(u, i) = f_\theta(\mathbf{x}_u)^T \; g_\phi(\mathbf{x}_i)
```

where $f_\theta$ is the user tower (maps user features to an embedding) and $g_\phi$ is the item tower. The key engineering insight: at serving time, item embeddings are precomputed and indexed for approximate nearest neighbor (ANN) retrieval, enabling sub-millisecond candidate generation over millions of items. Only the user embedding needs to be computed at request time.

Training uses sampled softmax with in-batch negatives:

```math
\mathcal{L} = -\sum_{(u,i^+)} \log \frac{\exp(\text{score}(u, i^+) / \tau)}{\exp(\text{score}(u, i^+) / \tau) + \sum_{i^- \in \mathcal{N}} \exp(\text{score}(u, i^-) / \tau)}
```

where $\tau$ is a temperature parameter that controls the sharpness of the distribution and $\mathcal{N}$ is the set of in-batch negatives. Using other items in the same mini-batch as negatives is memory-efficient and naturally provides harder negatives (popular items appear more often).

### Session-Based Recommendation (GRU4Rec)

Sometimes you don't know who the user is. Anonymous visitors, new users with no history, or privacy-constrained settings all lack a user profile. GRU4Rec handles this by predicting the next item from the sequence of items viewed in the current session alone.

The model processes the session as a sequence with a Gated Recurrent Unit (GRU):

```math
\mathbf{h}_t = \text{GRU}(\mathbf{e}_{i_t}, \mathbf{h}_{t-1})
```

```math
\hat{y} = \text{softmax}(\mathbf{h}_t \mathbf{E}^T)
```

where $\mathbf{e}_{i_t}$ is the embedding of the item at position $t$, $\mathbf{h}_t$ is the hidden state encoding the session so far, and $\mathbf{E}$ is the item embedding matrix. The output $\hat{y}$ is a probability distribution over all items for the next click. The GRU's gating mechanism lets it learn which earlier items in the session are still relevant and which to forget.

### Tradeoffs and Alternatives

**CF vs. matrix factorization**: User/item-based CF is simple and interpretable — you can explain "we recommended this because users like you also liked it." Matrix factorization is more accurate on sparse data but the latent factors are opaque. For cold-start items (new items with no ratings), neither works well; content-based features are needed.

**ALS vs. SGD for matrix factorization**: ALS fixes one factor matrix and solves for the other as a closed-form linear system, then alternates. It avoids learning rate tuning and parallelizes naturally, but uses more memory. SGD is more memory-efficient and handles streaming updates, but requires careful learning rate scheduling. This engine implements both.

**Two-tower vs. full-interaction models**: The two-tower architecture sacrifices some accuracy (user and item features don't interact until the final dot product) for massive serving speed (precomputed item embeddings + ANN). Full-interaction models like deep cross networks are more expressive but require scoring every candidate at request time, which is impractical for millions of items.

**GRU4Rec vs. Transformer-based**: GRU4Rec is lightweight and fast for short sessions (5-20 items). Transformer-based models (SASRec, BERT4Rec) capture longer-range dependencies but are heavier. For most e-commerce sessions, GRU4Rec is sufficient and significantly cheaper to serve.

### System Architecture

```mermaid
flowchart TD
    subgraph Collaborative["Collaborative Filtering"]
        UserCF["User-Based CF"]
        ItemCF["Item-Based CF"]
        MF["Matrix Factorization (ALS/SGD)"]
    end

    subgraph Neural["Neural Models"]
        TwoTower["Two-Tower Retrieval"]
        GRU4Rec["GRU4Rec (Session-Based)"]
    end

    subgraph Evaluation["Evaluation Suite"]
        Metrics["NDCG / MAP / MRR / HR@K"]
        Splitter["Temporal / Random Split"]
        ABTest["A/B Test Simulator"]
    end

    UserData["User-Item Interactions"] --> Collaborative
    UserData --> Neural
    SessionData["Session Logs"] --> GRU4Rec

    Collaborative --> Candidates["Candidate Items"]
    Neural --> Candidates
    Candidates --> Ranker["Re-Ranking Layer"]
    Ranker --> TopK["Top-K Recommendations"]

    TopK --> Evaluation
```

### Recommendation Pipeline

```mermaid
sequenceDiagram
    participant User
    participant Gateway
    participant Retrieval
    participant Ranker
    participant Store

    User->>Gateway: Request recommendations
    Gateway->>Retrieval: Get candidates (two-tower ANN)
    Retrieval->>Store: Fetch user features
    Store-->>Retrieval: User embedding
    Retrieval-->>Gateway: Top-500 candidates
    Gateway->>Ranker: Re-rank with full features
    Ranker-->>Gateway: Top-20 scored items
    Gateway-->>User: Personalized recommendations
```

### Model Training Lifecycle

```mermaid
stateDiagram-v2
    [*] --> DataIngestion: New interaction data
    DataIngestion --> FeatureExtraction: Parse ratings/clicks
    FeatureExtraction --> Training: Build train/test split
    Training --> Validation: Evaluate on held-out set
    Validation --> Deployed: Metrics pass threshold
    Validation --> Training: Metrics below threshold (retune)
    Deployed --> Serving: Load model + ANN index
    Serving --> Monitoring: Track online metrics
    Monitoring --> DataIngestion: Drift detected (retrain)
    Monitoring --> Serving: Metrics stable
```

### Training Pipeline Timeline

```mermaid
gantt
    title Recommendation Model Training Pipeline
    dateFormat X
    axisFormat %s

    section Data Prep
        Load interactions     :0, 2
        Temporal train/test split :2, 3
        Build user/item features  :3, 5

    section Collaborative Models
        Train User-CF         :5, 7
        Train Item-CF         :5, 7
        Train MF (ALS)        :5, 9

    section Neural Models
        Train Two-Tower       :5, 11
        Build ANN index       :11, 12
        Train GRU4Rec         :5, 10

    section Evaluation
        Compute NDCG/MAP/MRR  :12, 14
        A/B test simulation   :14, 16
```

### Key References

- Koren et al., "Matrix Factorization Techniques for Recommender Systems" (2009) — [IEEE Computer](https://doi.org/10.1109/MC.2009.263)
- Hidasi et al., "Session-based Recommendations with Recurrent Neural Networks" (2016) — [arXiv:1511.06939](https://arxiv.org/abs/1511.06939)
- Yi et al., "Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations" (2019) — [RecSys](https://doi.org/10.1145/3298689.3346996)
- Covington et al., "Deep Neural Networks for YouTube Recommendations" (2016) — [RecSys](https://doi.org/10.1145/2959100.2959190)
- Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit Feedback" (2009) — [UAI](https://arxiv.org/abs/1205.2618)

## Real-World Applications

Recommendation engines are among the most commercially impactful applications of machine learning. They drive engagement, revenue, and user satisfaction by surfacing relevant content from catalogs too large for any person to browse manually. The techniques in this project — collaborative filtering, neural retrieval, and session-based models — are the same approaches used by major platforms at scale.

| Industry | Use Case | Impact |
|----------|----------|--------|
| E-Commerce | Personalized product recommendations based on purchase history and browsing behavior | Drives 15-35% of revenue for major retailers by surfacing products customers wouldn't find on their own |
| Streaming Media | Movie, music, and podcast suggestions tailored to individual taste profiles | Reduces churn by keeping users engaged; estimated to save Netflix $1B/year in retention |
| News & Content | Article and feed ranking that balances relevance, recency, and diversity | Increases time-on-site and ad revenue while reducing information overload for readers |
| Advertising Technology | Matching ads to users based on implicit interest signals and session context | Improves click-through rates 2-5x over untargeted ads, directly increasing ad revenue |
| Job Matching | Recommending job postings to candidates and candidates to recruiters based on skills and preferences | Reduces time-to-hire by 25-40% by surfacing strong matches that keyword search misses |

## Project Structure

```
recommendation-engine/
├── src/
│   ├── __init__.py
│   ├── collaborative/
│   │   ├── __init__.py
│   │   ├── user_cf.py             # User-based collaborative filtering
│   │   ├── item_cf.py             # Item-based collaborative filtering
│   │   └── matrix_factorization.py # ALS and SGD matrix factorization
│   ├── neural/
│   │   ├── __init__.py
│   │   ├── two_tower.py           # Two-tower retrieval model
│   │   ├── tower_modules.py       # User and item tower networks
│   │   └── ann_index.py           # Approximate nearest neighbor index
│   ├── session/
│   │   ├── __init__.py
│   │   ├── gru4rec.py             # GRU-based session recommendation
│   │   ├── session_dataset.py     # Session windowing and batching
│   │   └── trainer.py             # Training loop with BPR / cross-entropy loss
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py             # NDCG, MAP, MRR, Hit Rate, Coverage
│       ├── splitters.py           # Temporal and random train/test split
│       └── ab_simulator.py        # Simulated A/B test comparison
├── configs/
├── data/
│   └── sample_ratings/
├── notebooks/
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Train matrix factorization on sample ratings
python -m src.collaborative.matrix_factorization --input data/sample_ratings/ --factors 64 --epochs 20

# Train two-tower model
python -m src.neural.two_tower --input data/sample_ratings/ --dim 128 --epochs 10

# Train session-based model
python -m src.session.gru4rec --input data/sample_ratings/sessions.csv --hidden 256

# Evaluate all models
python -m src.evaluation.metrics --models mf,two_tower,gru4rec --k 10
```

## Implementation Details

### What makes this non-trivial

- **ALS optimization**: Matrix factorization uses alternating least squares — fixing user factors and solving for item factors as a closed-form linear system, then alternating. This avoids learning rate tuning and converges faster than SGD on sparse data, with each step solving $\mathbf{Q} = (\mathbf{P}^T\mathbf{P} + \lambda \mathbf{I})^{-1} \mathbf{P}^T \mathbf{R}$.
- **In-batch negatives**: The two-tower model uses other items in the same mini-batch as negatives, which is memory-efficient and provides hard negatives. Popular items appear more often as negatives, naturally correcting for popularity bias without explicit debiasing.
- **Session windowing**: GRU4Rec requires careful session preprocessing — splitting click streams by session boundaries, padding variable-length sequences, and using session-parallel mini-batches where each position in the batch is a different active session. This maximizes GPU utilization on variable-length data.
- **Temporal evaluation**: The splitter uses time-based splits (train on past, test on future) rather than random splits, which prevents data leakage and gives realistic offline metrics. Random splits artificially inflate accuracy by letting the model "see the future."
- **ANN serving**: Item embeddings from the two-tower model are indexed with FAISS for approximate nearest neighbor search, enabling sub-millisecond retrieval over millions of items at serving time with configurable recall-latency tradeoffs via $\text{nprobe}$ and $\text{nlist}$ parameters.
