<div align="center">
<h1>RAD & RAD-2: Reinforcement Learning for Autonomous Driving</h1>
</div>

---

<div align="center">
<h2>RAD-2: Scaling Reinforcement Learning in a Generator-Discriminator Framework</h2>

[Hao Gao](https://scholar.google.com/citations?user=U4zbmyIAAAAJ&hl=zh-CN&oi=ao)<sup>1</sup>, 
[Shaoyu Chen](https://scholar.google.com/citations?user=PIeNN2gAAAAJ&hl=en&oi=sra)<sup>2,†</sup>, 
[Yifan Zhu](https://stevenzzz07.github.io/)<sup>2</sup>, 
[Yuehao Song](https://scholar.google.com/citations?user=7sqkA-MAAAAJ&hl=zh-CN)<sup>1</sup>, 
[Wenyu Liu](http://eic.hust.edu.cn/professor/liuwenyu/)<sup>1</sup>, 
[Qian Zhang](https://scholar.google.com/citations?user=pCY-bikAAAAJ&hl=zh-CN)<sup>2</sup>, 
[Xinggang Wang](https://xwcv.github.io/)<sup>1,📧</sup>

<sup>1</sup> Huazhong University of Science and Technology, &nbsp; <sup>2</sup> Horizon Robotics  
<sup>†</sup> Project lead &nbsp; <sup>📧</sup> Corresponding author

<br>

[![Project Page](https://img.shields.io/badge/Project%20Page-hgao--cv.github.io%2FRAD--2-blue)](https://hgao-cv.github.io/RAD-2/)
[![arXiv](https://img.shields.io/badge/arXiv-2604.15308-red?logo=arXiv&logoColor=red)](https://arxiv.org/abs/2604.15308)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
</div>

---

<div align="center">
<h2>RAD: Training an End-to-End Driving Policy via Large-Scale 3DGS-based Reinforcement Learning</h2>

[Hao Gao](https://scholar.google.com/citations?user=U4zbmyIAAAAJ&hl=zh-CN&oi=ao)<sup>1</sup>, 
[Shaoyu Chen](https://scholar.google.com/citations?user=PIeNN2gAAAAJ&hl=en&oi=sra)<sup>1,2,†</sup>, 
[Bo Jiang](https://scholar.google.com)<sup>1</sup>, 
[Bencheng Liao](https://scholar.google.com)<sup>1</sup>, 
[Yiang Shi](https://scholar.google.com)<sup>1</sup>, 
[Xiaoyang Guo](https://scholar.google.com)<sup>2</sup>, 
[Yuechuan Pu](https://scholar.google.com)<sup>2</sup>, 
Haoran Yin<sup>2</sup>, Xiangyu Li<sup>2</sup>, Xinbang Zhang<sup>2</sup>, Ying Zhang<sup>2</sup>, 
[Wenyu Liu](http://eic.hust.edu.cn/professor/liuwenyu/)<sup>1</sup>, 
[Qian Zhang](https://scholar.google.com/citations?user=pCY-bikAAAAJ&hl=zh-CN)<sup>2</sup>, 
[Xinggang Wang](https://xwcv.github.io/)<sup>1,📧</sup>

<sup>1</sup> Huazhong University of Science and Technology, &nbsp; <sup>2</sup> Horizon Robotics  
<sup>†</sup> Project lead &nbsp; <sup>📧</sup> Corresponding author

<br>

[![Project Page](https://img.shields.io/badge/Project%20Page-hgao--cv.github.io%2FRAD-blue)](https://hgao-cv.github.io/RAD/)
[![arXiv](https://img.shields.io/badge/arXiv-2502.13144-red?logo=arXiv&logoColor=red)](https://arxiv.org/pdf/2502.13144)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
</div>

<div align="center">
  <img src="./assets/framework.png" width="90%">
</div>

## 📰 News

- **[2026.12.01]** We have released our new paper **DriveEL: Learning to Drive from Experience** on [arXiv](https://arxiv.org/pdf/2612.01252). More details are available on our [project homepage](https://ambitious-idiot.github.io/driveel-project/). We warmly welcome everyone to follow our work and share your feedback! 🔥

- **[2026.10.31]** **RAD-2 has been accepted by TPAMI!** 🎉🎉🎉

- **[2026.04.17]** We have released the RAD-2 paper on [arXiv](https://arxiv.org/abs/2604.15308). More details are available on our [project homepage](https://hgao-cv.github.io/RAD-2/).

- **[2025.11.04]** Good news! 🎉 The **ReconDreamer-RL** team has now **open-sourced their reconstructed 3DGS environments** based on nuScenes. You can find the release here: 👉 [ReconDreamer-RL Environments](https://github.com/GigaAI-research/ReconDreamer-RL)

- **[2025.09.28]** We have released core code for RL training.

- **[2025.09.18]** **RAD has been accepted by NeurIPS 2025!** 🎉🎉🎉

- **[2025.02.18]** We released our paper on Arxiv. Code are coming soon. Please stay tuned! ☕️


## 📌 RAD Training Discussion & Reference

We have created a **central discussion issue** for RAD training details. You can view and participate in the discussion here: [RAD Training Details Issue](https://github.com/hustvl/RAD/issues/2). We also hope that the experiences and tips shared there will be helpful for your **own RL-related training**, not limited to RAD.

## 🎯 How to Use
- Project Structure
``` bash
.
├── data/                        # Action anchors for planning/control
├── compute_advantage.py         # Script for computing RL advantages and evaluation metrics
├── generate_action_anchor.py    # Script for generating action anchors for planning/control
├── planning_head.py             # Planning head module
├── utils.py                     # Utility functions for training and evaluation
└── README.md
```

- Run Key Scripts
``` bash
# You can quickly test the core functionality by running the provided scripts.
# Generate action anchors
python generate_action_anchor.py

# Run the planning head module
python planning_head.py

# Compute advantage metrics
python compute_advantage.py
```

- Using Your Own Data
> To integrate this project into your pipeline and use your own data, follow these steps:
>
> 1. **Replace the Planning Head**  
>    Use `planning_head.py` to replace the head of your end-to-end algorithm.
>
> 2. **Prepare the Closed-Loop Environment**  
>    Set up your closed-loop environment and collect closed-loop data.
>
> 3. **Compute Advantages and Train the Model**  
>    Use `compute_advantage.py` to calculate advantage values from the collected data, and then use them for model training.

## 📚 Citation
If you find RAD useful in your research or applications, please consider giving us a star &#127775; and citing it by the following BibTeX entry.


```bibtex
@article{gao2026rad,
  title={Rad: Training an end-to-end driving policy via large-scale 3dgs-based reinforcement learning},
  author={Gao, Hao and Chen, Shaoyu and Jiang, Bo and Liao, Bencheng and Shi, Yiang and Guo, Xiaoyang and Pu, Yuechuan and Li, Xiangyu and Liu, Wenyu and Zhang, Qian and others},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={32551--32576},
  year={2026}
}

@article{gao2026rad,
  title={Rad-2: Scaling reinforcement learning in a generator-discriminator framework},
  author={Gao, Hao and Chen, Shaoyu and Zhu, Yifan and Song, Yuehao and Liu, Wenyu and Zhang, Qian and Wang, Xinggang},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2026},
  publisher={IEEE}
}

```

