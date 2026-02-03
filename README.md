# High-Order Graph Neural Networks for Enhancing User Multi-Interest Fairness and Item Diversity


📢 📊 📊 📊 --------- **UPDATE**: NEW RESULTS AND NEW DATASETS! ------------📊 📊 📊 📢


![System](figs/fsystem.png)


## Abstract
Traditional recommender systems (RS) prioritize utility-based optimization while often neglecting fairness and diversity considerations. These systems fail to adequately model the full range of user interests and item characteristics, resulting in unfair exposure disparities where popular items receive disproportionate visibility, while niche content remains underexposed. This misalignment between diverse user interests and homogeneous recommendations limit user exploration and contribute to inequitable market dynamics for content creators. This research explores fairness in user multi-interest and item diversity, specifically examining how recommendations can better serve users with diverse interests while ensuring balanced exposure across item categories and user segments. We propose a novel RS architecture based on High-Order Graph Neural Networks, utilizing a neighborhood sampling strategy that incorporates both item categories and user segments, ensuring more effective modeling of multi-user interests and item characteristics to mitigate recommendation biases. We evaluate our proposed model against several baseline architectures, assessing its performance in terms of utility, multi-interest fairness alignment, and item exposure diversity.

## Datasets

- [MovieLens (100K and 1M)](https://grouplens.org/datasets/movielens/)
- [Animes](https://www.kaggle.com/datasets/marlesson/myanimelist-dataset-animes-profiles-reviews)
- [Epinion](https://www.cse.msu.edu/%7Etangjili/datasetcode/truststudy.htm)



## Models

- Baseline GNN-based Recommender System Architectures: [LightGC](https://arxiv.org/abs/2002.02126), [CAGCN](https://arxiv.org/abs/2207.06221), [UltraGCN](https://arxiv.org/abs/2110.15114)
- Fairness-Aware Models: [ARL](https://arxiv.org/abs/2006.13114), [DRO](https://arxiv.org/abs/1806.08010)
- Our models: Multi-Interest, Multi-Preference, Multi-Fairness


## Results


For each dataset, we evaluate our models using the GNN architectures, both with and without the integration of fairness-aware components. We run each experiment 5 times, we report the average and standard deviation. 



![Anime Results](figs/anines_recall_tradeoff_plot.png)

![ML-1m Results](figs/ml1m_recall_tradeoff_plot.png)

![ML-100k Results](figs/ml100k_recall_tradeoff_plot.png)

![Epinion Results](figs/epinion_recall_tradeoff_plot.png)


### Movie Lens: ml-1m

| Model           | Arch      | Setup     | Recall         | Fairness       | Diversity       |
|----------------|-----------|-----------|----------------|----------------|-----------------|
| RecSys         | LightGCN  | Baseline  | 0.00531 ± 0.00034 | 0.00142 ± 0.00031 | 0.00069 ± 0.00032 |
|                |           | ARL       | 0.00549 ± 0.00023 | 0.00190 ± 0.00039 | 0.00035 ± 0.00011 |
|                |           | DRO       | 0.00509 ± 0.00037 | 0.00149 ± 0.00033 | 0.00057 ± 0.00024 |
|                | CAGCN     | Baseline  | 0.00523 ± 0.00040 | 0.00142 ± 0.00023 | 0.00052 ± 0.00024 |
|                |           | ARL       | 0.00557 ± 0.00050 | 0.00169 ± 0.00019 | 0.00059 ± 0.00029 |
|                |           | DRO       | 0.00526 ± 0.00030 | 0.00141 ± 0.00023 | 0.00062 ± 0.00029 |
|                | UltraGCN  | Baseline  | 0.00754 ± 0.00084 | 0.00181 ± 0.00054 | 0.00660 ± 0.00328 |
|                |           | ARL       | 0.00496 ± 0.00041 | 0.00179 ± 0.00041 | 0.01201 ± 0.00088 |
|                |           | DRO       | 0.00889 ± 0.00107 | 0.00352 ± 0.00072 | 0.00090 ± 0.00039 |
| Multi-Interest | LightGCN  | Baseline  | 0.00556 ± 0.00009 | 0.00256 ± 0.00057 | 🔷 **0.00003** ± 0.00002 |
|                |           | ARL       | 0.00768 ± 0.00060 | 0.00179 ± 0.00052 | 0.00112 ± 0.00033 |
|                |           | DRO       | 0.00576 ± 0.00031 | 0.00178 ± 0.00065 | 0.00016 ± 0.00012 |
|                | CAGCN     | Baseline  | 0.00631 ± 0.00094 | 0.00166 ± 0.00061 | 0.00007 ± 0.00008 |
|                |           | ARL       | 0.00713 ± 0.00095 | 0.00212 ± 0.00047 | 0.00119 ± 0.00052 |
|                |           | DRO       | 0.00613 ± 0.00102 | 0.00267 ± 0.00061 | 0.00020 ± 0.00017 |
|                | UltraGCN  | Baseline  | 0.00707 ± 0.00046 | 0.00322 ± 0.00053 | 0.00029 ± 0.00020 |
|                |           | ARL       | 0.00364 ± 0.00074 | 0.00143 ± 0.00039 | 0.00977 ± 0.00242 |
|                |           | DRO       | 🟩 **0.01010** ± 0.00087 | 0.00462 ± 0.00033 | 0.00288 ± 0.00423 |
| Multi-Preference| LightGCN | Baseline  | 0.00604 ± 0.00098 | 0.00179 ± 0.00046 | 0.00005 ± 0.00006 |
|                |           | ARL       | 0.00659 ± 0.00081 | 0.00247 ± 0.00030 | 0.00130 ± 0.00075 |
|                |           | DRO       | 0.00525 ± 0.00032 | 0.00159 ± 0.00050 | 0.00009 ± 0.00004 |
|                | CAGCN     | Baseline  | 0.00628 ± 0.00049 | 0.00194 ± 0.00021 | 0.00012 ± 0.00019 |
|                |           | ARL       | 0.00692 ± 0.00152 | 0.00225 ± 0.00017 | 0.00154 ± 0.00158 |
|                |           | DRO       | 0.00524 ± 0.00023 | 🔶 **0.00137** ± 0.00011 | 0.00026 ± 0.00012 |
|                | UltraGCN  | Baseline  | 0.00389 ± 0.00044 | 0.00150 ± 0.00033 | 0.00023 ± 0.00009 |
|                |           | ARL       | 0.00350 ± 0.00088 | 0.00176 ± 0.00045 | 0.00386 ± 0.00156 |
|                |           | DRO       | 0.00653 ± 0.00135 | 0.00192 ± 0.00151 | 0.00198 ± 0.00154 |
| Multi-Fairness | LightGCN  | Baseline  | 0.00591 ± 0.00053 | 0.00193 ± 0.00050 | 0.00009 ± 0.00006 |
|                |           | ARL       | 0.00621 ± 0.00072 | 0.00236 ± 0.00060 | 0.00115 ± 0.00078 |
|                |           | DRO       | 0.00615 ± 0.00046 | 0.00089 ± 0.00044 | 0.00010 ± 0.00004 |
|                | CAGCN     | Baseline  | 0.00628 ± 0.00068 | 0.00222 ± 0.00047 | 0.00010 ± 0.00008 |
|                |           | ARL       | 0.00641 ± 0.00132 | 0.00217 ± 0.00065 | 0.00154 ± 0.00085 |
|                |           | DRO       | 0.00557 ± 0.00098 | 0.00188 ± 0.00050 | 0.00030 ± 0.00028 |
|                | UltraGCN  | Baseline  | 0.00642 ± 0.00116 | 0.00236 ± 0.00053 | 0.00089 ± 0.00097 |
|                |           | ARL       | 0.00329 ± 0.00035 | 0.00093 ± 0.00048 | 0.00271 ± 0.00133 |
|                |           | DRO       | ✅ **0.01099** ± 0.00162 | 0.00555 ± 0.00090 | 0.00496 ± 0.00296 |


### Anime

| Model           | Arch      | Setup     | Recall (±)                          | Fairness (±)                        | Diversity (±)                        |
|-----------------|-----------|-----------|-------------------------------------|-------------------------------------|--------------------------------------|
| RecSys          | LightGCN  | Baseline  | 0.00059 ± 0.00059                   | 0.00047 ± 0.00047                   | 0.00016 ± 0.00015                |
|                 |           | ARL       | 0.00055 ± 0.00073                   | 0.00016 ± 0.00021                   | 0.00021 ± 0.00012                    |
|                 |           | DRO       | 0.00205 ± 0.00103                   | 0.00117 ± 0.00075                   | 0.00021 ± 0.00016                    |
|                 | CAGCN     | Baseline  | 0.00130 ± 0.00106                   | 0.00046 ± 0.00046                   | 0.00029 ± 0.00029                    |
|                 |           | ARL       | 0.00183 ± 0.00123                   | 0.00033 ± 0.00036                   | 0.00018 ± 0.00016                    |
|                 |           | DRO       | 0.00168 ± 0.00091                   | 0.00076 ± 0.00072                   | 0.00034 ± 0.00027                    |
|                 | UltraGCN  | Baseline  | 0.55205 ± 0.00224                   | 0.22279 ± 0.00117                   | 0.05501 ± 0.00087                    |
|                 |           | ARL       | ✅ **0.55213** ± 0.00075            | 0.22313 ± 0.00069                   | 0.05518 ± 0.00021                    |
|                 |           | DRO       | 0.55165  ± 0.00030            | 0.22276 ± 0.00035                   | 0.05537 ± 0.00042                    |
| Multi-Interest  | LightGCN  | Baseline  | 0.00059 ± 0.00059                   | 0.00010 ± 0.00020                   | 0.00088 ± 0.00056                    |
|                 |           | ARL       | 0.00140 ± 0.00077                   | 0.00092 ± 0.00078                   | 0.00082 ± 0.00049                    |
|                 |           | DRO       | 0.00083 ± 0.00079                   | 0.00047 ± 0.00066                   | 0.00179 ± 0.00123                    |
|                 | CAGCN     | Baseline  | 0.00047 ± 0.00065                   | 🔶 **0.00001** ± 0.00001           | 0.00085 ± 0.00046                    |
|                 |           | ARL       | 0.00123 ± 0.00084                   | 0.00022 ± 0.00039                   | 0.00058 ± 0.00044                    |
|                 |           | DRO       | 0.00083 ± 0.00079                   | 0.00028 ± 0.00041                   | 0.00178 ± 0.00060                    |
|                 | UltraGCN  | Baseline  | 0.48057 ± 0.01009                   | 0.19268 ± 0.00314                   | 0.01114 ± 0.00165                    |
|                 |           | ARL       | 0.55201 ± 0.00083                   | 0.22285 ± 0.00038                   | 0.10516 ± 0.05249                    |
|                 |           | DRO       | 0.47640 ± 0.00900                   | 0.19171 ± 0.00585                   | 0.00773 ± 0.00332                    |
| Multi-Preference| LightGCN  | Baseline  | 0.00239 ± 0.00198                   | 0.00037 ± 0.00034                   | 0.00044 ± 0.00019                    |
|                 |           | ARL       | 0.00110 ± 0.00106                   | 0.00031 ± 0.00038                   | 0.00072 ± 0.00056                    |
|                 |           | DRO       | 0.00096 ± 0.00128                   | 0.00038 ± 0.00049                   | 0.00077 ± 0.00086                    |
|                 | CAGCN     | Baseline  | 0.00189 ± 0.00194                   | 0.00039 ± 0.00058                   | 0.00058 ± 0.00045                    |
|                 |           | ARL       | 0.00147 ± 0.00138                   | 0.00039 ± 0.00040                   | 0.00072 ± 0.00056                    |
|                 |           | DRO       | 0.00160 ± 0.00175                   | 0.00097 ± 0.00124                   | 0.00041 ± 0.00028                    |
|                 | UltraGCN  | Baseline  | 0.47583 ± 0.00400                   | 0.19289 ± 0.00387                   | 0.01729 ± 0.00189                    |
|                 |           | ARL       | 0.55133 ± 0.00085                   | 0.22270 ± 0.00067                   | 0.16209 ± 0.03770                    |
|                 |           | DRO       | 0.47115 ± 0.00609                   | 0.18993 ± 0.00611        | 0.00701 ± 0.00855                    |
| Multi-Fairness  | LightGCN  | Baseline  | 0.00067 ± 0.00062                   | 0.00016 ± 0.00034                   | 0.00202 ± 0.00182                    |
|                 |           | ARL       | 0.00128 ± 0.00101                   | 0.00026 ± 0.00040                   | 0.00081 ± 0.00071                    |
|                 |           | DRO       | 0.02787 ± 0.00299                   | 0.01313 ± 0.00597                   | 🔷 **0.00013** ± 0.00007             |
|                 | CAGCN     | Baseline  | 0.00130 ± 0.00106                   | 0.00064 ± 0.00041                   | 0.00061 ± 0.00046                    |
|                 |           | ARL       | 0.00154 ± 0.00079                   | 0.00056 ± 0.00049                   | 0.00077 ± 0.00072                    |
|                 |           | DRO       | 0.00166 ± 0.00141                   | 0.00037 ± 0.00049                   | 0.00170 ± 0.00090                    |
|                 | UltraGCN  | Baseline  | 0.42856 ± 0.01052                   | 0.17403 ± 0.00591                   | 0.00888 ± 0.00181                    |
|                 |           | ARL       | 🟩 **0.55164** ± 0.00063            | 0.22275 ± 0.00045                   | 0.18067 ± 0.08958                    |
|                 |           | DRO       | 0.02550 ± 0.00663                   | 0.01285 ± 0.00814                   | 0.00053 ± 0.00018                    |



### Movie Lens: ml-100k

| Model           | Arch      | Setup     | Recall (±)                          | Fairness (±)                        | Diversity (±)                        |
|-----------------|-----------|-----------|-------------------------------------|-------------------------------------|--------------------------------------|
| RecSys          | LightGCN  | Baseline  | 0.06624 ± 0.00313                   | 0.02456 ± 0.00204                   | 0.01345 ± 0.00222                    |
|                 |           | ARL       | 0.06904 ± 0.00282                   | 0.02387 ± 0.00208                   | 0.01428 ± 0.00173                    |
|                 |           | DRO       | 0.06326 ± 0.00247                   | 0.02294 ± 0.00160                   | 0.01301 ± 0.00250                    |
|                 | CAGCN     | Baseline  | 0.06763 ± 0.00175                   | 0.02482 ± 0.00119                   | 0.01384 ± 0.00158                    |
|                 |           | ARL       | 0.07091 ± 0.00251                   | 0.02418 ± 0.00144                   | 0.01515 ± 0.00131                    |
|                 |           | DRO       | 0.06694 ± 0.00151                   | 0.02468 ± 0.00127                   | 0.01370 ± 0.00205                    |
|                 | UltraGCN  | Baseline  | 0.05021 ± 0.00336                   | 0.01884 ± 0.00253                   | 🔷 **0.00886** ± 0.00096             |
|                 |           | ARL       | ✅ **0.07291** ± 0.00197            | 0.02435 ± 0.00143                   | 0.01652 ± 0.00113                    |
|                 |           | DRO       | 0.05999 ± 0.00218                   | 0.02186 ± 0.00203                   | 0.01187 ± 0.00191             |
| Multi-Interest  | LightGCN  | Baseline  | 0.06664 ± 0.00313                   | 0.02461 ± 0.00210                   | 0.01338 ± 0.00214                    |
|                 |           | ARL       | 0.06894 ± 0.00270                   | 0.02356 ± 0.00206                   | 0.01414 ± 0.00176                    |
|                 |           | DRO       | 0.06308 ± 0.00250                   | 0.02314 ± 0.00163                   | 0.01286 ± 0.00245                    |
|                 | CAGCN     | Baseline  | 0.06742 ± 0.00173                   | 0.02482 ± 0.00125                   | 0.01378 ± 0.00161                    |
|                 |           | ARL       | 🟩 **0.07092** ± 0.00244            | 0.02419 ± 0.00151                   | 0.01505 ± 0.00134                    |
|                 |           | DRO       | 0.06686 ± 0.00154                   | 0.02466 ± 0.00130                   | 0.01359 ± 0.00197                    |
|                 | UltraGCN  | Baseline  | 0.04999 ± 0.00320                   | 0.01878 ± 0.00253                   | 0.00893 ± 0.00095                    |
|                 |           | ARL       | 0.07290 ± 0.00198                   | 0.02426 ± 0.00151                   | 0.01648 ± 0.00110                    |
|                 |           | DRO       | 0.06011 ± 0.00209                   | 0.02186 ± 0.00195           | 0.01184 ± 0.00188                    |
| Multi-Preference| LightGCN  | Baseline  | 0.06684 ± 0.00308                   | 0.02444 ± 0.00210                   | 0.01341 ± 0.00209                    |
|                 |           | ARL       | 0.06901 ± 0.00271                   | 0.02354 ± 0.00208                   | 0.01415 ± 0.00174                    |
|                 |           | DRO       | 0.06324 ± 0.00248                   | 0.02313 ± 0.00160                   | 0.01283 ± 0.00249                    |
|                 | CAGCN     | Baseline  | 0.06738 ± 0.00173                   | 0.02480 ± 0.00123                   | 0.01385 ± 0.00159                    |
|                 |           | ARL       | 0.07091 ± 0.00250                   | 0.02417 ± 0.00148                   | 0.01510 ± 0.00137                    |
|                 |           | DRO       | 0.06693 ± 0.00156                   | 0.02466 ± 0.00130                   | 0.01363 ± 0.00199                    |
|                 | UltraGCN  | Baseline  | 0.05008 ± 0.00329                   | 0.01887 ± 0.00253                   | 0.00891 ± 0.00094                    |
|                 |           | ARL       | 0.07287 ± 0.00198                   | 0.02427 ± 0.00146                   | 0.01644 ± 0.00109                    |
|                 |           | DRO       | 0.06006 ± 0.00209                   | 0.02188 ± 0.00196                   | 0.01185 ± 0.00187                    |
| Multi-Fairness  | LightGCN  | Baseline  | 0.06724 ± 0.00304                   | 0.02457 ± 0.00205                   | 0.01347 ± 0.00214                    |
|                 |           | ARL       | 0.06919 ± 0.00269                   | 0.02355 ± 0.00210                   | 0.01411 ± 0.00176                    |
|                 |           | DRO       | 0.06343 ± 0.00246                   | 0.02310 ± 0.00161                   | 0.01290 ± 0.00248                    |
|                 | CAGCN     | Baseline  | 0.06766 ± 0.00174                   | 0.02480 ± 0.00122                   | 0.01378 ± 0.00159                    |
|                 |           | ARL       | 0.07093 ± 0.00251                   | 0.02416 ± 0.00147                   | 0.01509 ± 0.00134                    |
|                 |           | DRO       | 0.06689 ± 0.00153                   | 0.02465 ± 0.00129                   | 0.01362 ± 0.00197                    |
|                 | UltraGCN  | Baseline  | 0.05001 ± 0.00326                   | 🔶 **0.01872** ± 0.00251           | 0.00893 ± 0.00096                    |
|                 |           | ARL       | 0.07287 ± 0.00198                   | 0.02425 ± 0.00149                   | 0.01643 ± 0.00109                    |
|                 |           | DRO       | 0.06010 ± 0.00208                   | 0.02189 ± 0.00192                   | 0.01185 ± 0.00187                    |


### Epinion

| Model          | Arch      | Setup     | Recall        | Fairness      | Diversity     |
|----------------|-----------|-----------|----------------|----------------|----------------|
| RecSys         | LightGCN  | Baseline  | 0.00007 ± 0.00005 | 0.00011 ± 0.00006 | 0.00050 ± 0.00048 |
|                |           | ARL       | 0.00008 ± 0.00004 | 0.00014 ± 0.00008 | 0.00017 ± 0.00006 |
|                |           | DRO       | 0.00005 ± 0.00003 | 0.00010 ± 0.00005 | 0.00026 ± 0.00006 |
|                | CAGCN     | Baseline  | ✅ **0.00501 ± 0.00155** |🔶**0.00000 ± 0.00000** | 🔷**0.00000 ± 0.00000** |
|                |           | ARL       | ✅**0.00501 ± 0.00155** | 🔶**0.00000 ± 0.00000** | 🔷**0.00000 ± 0.00000** |
|                |           | DRO       | ✅**0.00501 ± 0.00155** | 🔶**0.00000 ± 0.00000** | 🔷**0.00000 ± 0.00000** |
|                | UltraGCN  | Baseline  | 0.00347 ± 0.00024 | 0.00326 ± 0.00052 | 0.05029 ± 0.00240 |
|                |           | ARL       | 0.00359 ± 0.00027 | 0.00288 ± 0.00049 | 0.03562 ± 0.00116 |
|                |           | DRO       | 0.00329 ± 0.00016 | 0.00300 ± 0.00080 | 0.02835 ± 0.00783 |
| Multi-Interest | LightGCN  | Baseline  | 0.00004 ± 0.00005 | 0.00006 ± 0.00006 | 0.00028 ± 0.00054 |
|                |           | ARL       | 0.00009 ± 0.00002 | 0.00016 ± 0.00005 | 0.00060 ± 0.00088 |
|                |           | DRO       | 0.00008 ± 0.00003 | 0.00016 ± 0.00008 | 0.00004 ± 0.00003 |
|                | CAGCN     | Baseline  | ✅**0.00501 ± 0.00155** | 0.00155 ± 0.00000 | 🔷**0.00000 ± 0.00000** |
|                |           | ARL       | ✅**0.00501 ± 0.00155** | 0.00155 ± 0.00000 | 🔷**0.00000 ± 0.00000** |
|                |           | DRO       | ✅**0.00501 ± 0.00155** | 0.00155 ± 0.00000 | 🔷**0.00000 ± 0.00000** |
|                | UltraGCN  | Baseline  | 0.00180 ± 0.00038 | 0.00128 ± 0.00070 | 0.00660 ± 0.00129 |
|                |           | ARL       | 0.00126 ± 0.00011 | 0.00205 ± 0.00023 | 0.01042 ± 0.00157 |
|                |           | DRO       | 0.00177 ± 0.00024 | 0.00132 ± 0.00058 | 0.00392 ± 0.00086 |



### Cosmetics

| Model           | Arch    | Setup      | Recall   | Fairness | Diversity |
|-----------------|----------|-----------|----------|----------|-----------|
| RecSys          | LightGCN | Baseline  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | ARL | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |     | DRO  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|          | CAGCN | Baseline     | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |      | ARL    | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | DRO    | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           | UltraGCN | Baseline | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | ARL  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|          |      | DRO  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
| Multi-Interest          | LightGCN | Baseline  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | ARL | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |     | DRO  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|          | CAGCN | Baseline     | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |      | ARL    | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | DRO    | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           | UltraGCN | Baseline | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|           |       | ARL  | 0 ± 0    | 0 ± 0    | 0 ± 0     |
|          |      | DRO  | 0 ± 0    | 0 ± 0    | 0 ± 0     |







## Hyperparameters

| Hyperparameter   | Baseline | DRO   | ARL   |
|------------------|----------|-------|-------|
| embedding_dim    | 64       | 64    | 64    |
| num_layers       | 2        | 2     | 2     |
| lr               | 0.001    | 0.001 | 0.001 |
| epochs           | 100      | 100   | 100   |
| batch_size       | 2048     | 2048  | 2048  |
| num_neighbors    | [3,3,3]  | [3,3,3] | [3,3,3] |
| patience         | 25       | 25    | 25    |
| L2 Reg           | 0.001    | 0.001 | 0.001 |
| DRO              | 0.0      | 0.5   | 0.0   |
| epsilon          | 0.1      | 0.5   | 0.5   |
| ARL              | 0.0      | 0.0   | 0.5   |
| beta             | 0.1      | 0.5   | 0.5   |
| k                | 20       | 20    | 20    |

The data was split 0.6/0.2/0.2 for training/validation/testing.

## Requirements
```bash
pip install -r requirements.txt
```

## Run
All the experiments on the `main.py` file
