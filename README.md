# Benchmarking and Enhancing Generalization in Imitation Based Policies

## Repository Metadata
* **Repository Name:** `2026-major-diffusion-policy-mtp`
* **GitHub Topics:** `major-project`,`robot-learning`,`robot-arm`,`artificial-intelligence`, `dexeterous-manipulation`, `robotics`, `imitation-learning`, `diffusion-policy`, `diffusion-transformer`, `franka-panda`, `ros1`, `pybullet`, `pytorch`

---

## 1. Project Title
**Benchmarking and Enhancing Generalization in Imitation Based Policies**
* **Author:** Dhruva Bhardwaj (2024JRB2063), Master of Technology in Robotics
* **Advisor:** Prof. Rohan Paul
* **Institution:** Center of Excellence on BIRD (Biologically Inspired Robots and Drones), Indian Institute of Technology Delhi
* **Date:** June 2026

---

## 2. Abstract
Teaching robots complex manipulation skills via Imitation Learning (IL) faces fundamental bottlenecks regarding sample efficiency, sim-to-real covariate shifts, and robust out-of-distribution spatial generalization. This thesis investigates the architectural efficacy and boundary conditions of conditional generative policies, focusing specifically on a Diffusion Policy with a Diffusion Transformer (DiT) core architecture configured for continuous, task-space trajectory synthesis. To evaluate policy resilience, a high-fidelity digital twin of a 7-DoF Franka Emika Panda workstation was engineered within the PyBullet physics engine, establishing controlled object initialization zones spanning 16 $cm^2$ to 64 $cm^2$. 

Our benchmarks demonstrate that while the DiT core exhibits strong spatial interpolation capabilities, performance degrades significantly under multi-camera configurations where the target object constitutes only a small fraction of a complex scene. We show that a compact ResNet-18 visual backbone outperforms deeper networks or Vision Transformers by extracting a coarser latent representation. This coarse representation retains only essential geometric structures, making it easier for the diffusion policy to learn by minimizing irrelevant background information. Furthermore, we characterize two primary optimization phenomena: first, the clear superiority of trajectory diversity over raw demonstration scale in bypassing the low-entropy "similarity trap"; and second, a late-phase functional alignment where physical task success rates sharply escalate long after macroscopic validation loss flattens, directly corresponding to a precise refinement in path smoothness and end-effector alignment. 

Additionally, we evaluate the role of low-dimensional proprioceptive history within the multi-modal framework. Our findings reveal that while proprioception is structurally vital to ground the policy's vertical coordinate framework—without which the execution fails entirely across random heights—it introduces a severe spatial bias. This dependency causes the model to over-index on historical joint trajectories and return to training initialization zones rather than fully grounding its spatial updates in dynamic visual changes. Finally, to bridge the simulation-to-reality gap, we detail the engineering of a distributed, multi-rate asynchronous Robot Operating System (ROS) execution pipeline on physical hardware. This framework partitions non-blocking 10 Hz perception processing, sub-sampled 25-step DDIM inference loops within a 150–250 ms latency budget, and stable 100 Hz joint impedance control, providing a reliable infrastructure for physical closed-loop behavioral cloning deployment.

---

## 3. System Overview
To isolate high-parameter deep learning inference jitter from strict, deterministic real-time control loops, the infrastructure decouples execution workloads across real-time hardware controllers and accelerated edge compute nodes synchronized via a high-speed local network.
* **Hardware Topology:** An industrial 7-DoF Franka Emika Panda robotic manipulator integrated with a parallel-jaw gripper.
* **Perceptual Configuration:** A flexible multi-camera sensor suite consisting of up to two Intel RealSense RGB-D nodes processing raw RGB streams directly. The setup is programmatically toggleable between single-view and dual-view configurations, spanning an elevated static workspace camera (third-person global view) and a wrist-mounted camera.
* **Simulation Framework:** A high-fidelity, coordinate-aligned virtual digital twin environment instantiated within the PyBullet physics engine that replicates extrinsic transformations and sensor fields-of-view for iterative policy verification.
* **Distributed Runtime Deployment Topology:** Workloads are partitioned into asynchronous communication loops across nodes to eliminate latency limits:
    1. *Observation Node (GPU System):* Polls and downsamples multi-view camera feeds and proprioceptive data, compiling them into a unified multi-modal observation packet at 10 Hz.
    2. *Policy Node (GPU System):* Ingests preprocessed observation packets and runs 25-step DDIM inference loops within a 150–250 ms budget, publishing continuous 8-step predicted action chunks.
    3. *Controller Node (Ubuntu RT System):* Ingests 10 Hz action chunks, unnormalizes targets, up-samples control commands from 10 Hz to 100 Hz, executes active action-stitching to smooth trajectory steps, and checks paths against a strict 3D workspace bounding box layer.
    4. *Polymetis Server:* Serves as the mid-level hardware bridge running Cartesian Impedance Control Mode, streaming commands directly to the low-level arm workspace at a up-sampled rate scaling up to 1 kHz.

---

## 4. Methodology
* **Receding Horizon Control (RHC) Formulation:** Models continuous visuomotor behavior cloning as an observation-conditioned trajectory denoising loop mapping sequence contexts to continuous futures. The policy explicitly constrains the context window to a total system horizon of $H = 12$ steps. At each control loop step $t$, observations are pooled over a fixed historical context horizon $T_{obs} = 2$.
* **State Space Configurations:**
    * *Multi-Modal Observation Encoding:* High-dimensional visual frames are compressed into spatial latent tokens via a pre-trained ResNet-18 visual backbone. Low-dimensional proprioceptive telemetry vectors $p_t \in \mathbb{R}^9$ are embedded via a Multi-Layer Perceptron (MLP). This vector encapsulates absolute task-space Cartesian tracking coordinates ($x_{ee}, y_{ee}, z_{ee}$), 4D end-effector orientation unit quaternions ($q_w, q_x, q_y, q_z$), and parallel-jaw gripper finger tracking coordinates ($w_{left}, w_{right}$).
* **Action Space Configuration:** Outputs a predicted future continuous task-space trajectory sequence over an 8-step prediction horizon ($T_{action} = 8$), coupled with a continuous binary gripper execution state parameter $g_{state} \in \{-1, 1\}$.
* **Transformer Denoising Core:** Employs a Multi-Modal Diffusion Transformer (DiT) core mapping spatial latent blocks to action tokens. Evaluated footprints range across model capacities from 9 million to 36 million parameters to capture multi-modal distributions. Regularization forces a dropout rate of 0.3 across transformer self-attention blocks.
* **Training and Optimization Infrastructure:**
    * *Loss Profile:* Minimizes Mean Squared Error (MSE) loss objectives against target forward-injected Gaussian noise tensors.
    * *Weight Stabilization:* Integrates an isolated Exponential Moving Average (EMA) shadow network copy updated via an inverse-power law dynamic warmup profile.
    * *Learning Schedule:* Governed via a cosine decay schedule profile initialized with a 1000-step linear warmup block.
    * *Boundary Constraints:* The experimental workspace bounds are strictly constrained inside a maximum 64 $cm^2$ interaction zone ($\pm4$ cm to $\pm5$ cm coordinate deviations) to replicate structured industrial primatives.

---

## 5. Results
* **Workspace Area Scaling & Perception Bottlenecks:** Policy execution tracking remains robust inside highly localized target boundaries (16 $cm^2$ and 32 $cm^2$). Scaling spatial envelopes to 64 $cm^2$ induces a severe perception bottleneck where global cameras suffer from low object-to-background pixel budgets and background visual clutter, leading to severe performance degradation.
* **Visual Backbone Scale Constraints:** Benchmarks prove that a lightweight ResNet-18 visual encoder significantly outperforms deeper model topologies or Vision Transformers (ViTs). Deeper configurations extract high-frequency environmental background details that trigger perceptual aliasing, whereas ResNet-18 provides a coarser geometric latent representation optimal for trajectory denoising.
* **The Similarity Trap vs. Behavioral Diversity:** Ablation testing across demonstration dataset scales (50, 100, and 150 samples) proves that raw data volume fails to scale performance if trajectories are highly redundant. Purging 50 repetitive expert files from the 150-sample set (a 33% reduction in raw data volume) restored policy spatial flexibility and execution success by forcing the DiT to escape the low-entropy similarity trap.
* **Late-Phase Functional Alignment:** Discovered an optimization window where physical task success and fine-grained end-effector alignment with the rotational posture of a target cube experience a sharp non-linear escalation late in training, long after the macroscopic validation loss curve has completely flattened.
* **Sensor Modality Dependencies:** Low-dimensional proprioceptive telemetry provides a critical anchor to ground the policy's vertical coordinate framework, without which execution fails completely across randomized task heights. However, it introduces a severe spatial bias that causes the model to over-index on historical joint paths and return directly to training initialization zones instead of fully grounding its paths in visual feed updates.
* **Emergent Adaptive Behaviors:** During closed-loop deployments, the tracking policy exhibited autonomous multi-step reactive error recovery, visual verification retry heuristics upon terminal grasp slips, and zero-shot generalization to novel object geometries and colors outside default training definitions.

---

## 6. Report Links

 | Document        | Link |
  |-----------------|------|
  | Thesis / Report | report/Dhruva_Bhardwaj_2024JRB2063_Thesis.pdf |
  | Presentation    | https://github.com/DhruvaBhardwaj404/Diffusion-Policy-MTP |

## 7. Citations
```bibtex
    @mastersthesis{DhruvaBhardwaj2026,
  author  = {Bhardwaj, Dhruva},
  title   = {Benchmarking and Enhancing Generalization in Imitation Based Policies},
  school  = {Indian Institute of Technology Delhi},
  year    = {2026},
  note   = {M.Tech Robotics (JRB), CoE-BIRD}
}
```


## 8. Team

| Role           | Name             |
| ---------------|------------------|
| Student(s)     | Dhruva Bhardwaj  |
| Supervisor(s)  | Prof. Rohan Paul |