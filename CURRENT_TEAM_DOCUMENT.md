

# 

# Technical Requirements Document

## AI Stem Separation

## SENIOR SOFTWARE ENGINEERING PROJECT CS\_461\_400\_F2025

## Cameron Brooks Austin Yovanno Jose Cervantes Haedon Kaufman Ryan O’Rourke

# Change Log

Major changes only. What, Who, and When. Table can grow as needed.

| Change | Author | Date |
| :---- | :---- | :---- |
| Initial Draft | Ryan O’Rourke | 10/16/2025 |
| Added Detailed Specification | Jose Cervantes | 10/17/2025 |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |

# Introduction

Artificial intelligence and machine learning are central to modern computing, powering applications in language, vision, automation, and audio processing. In audio, deep-learning models have enabled new creative and technical capabilities, including automatic separation of mixed recordings into individual stems such as vocals, drums, and instruments.

Our team’s project, **AI Stem Separation**, focuses on building a functional application that performs the task of stem separation using a model designed and trained entirely from scratch. Instead of relying on existing pretrained frameworks, we will implement each stage ourselves, including data preprocessing, model architecture, training, and evaluation. The result will be a working program capable of separating mixed audio into isolated components while giving us full control over how the system learns and performs. The model’s design is based on the U-Net architecture introduced by Ronneberger et al. \[0\], whose encoder and decoder structure has proven effective for segmentation tasks across multiple domains, including audio.

### Diagram of U-Net Architecture

![][image1]

**Figure 1\.** U-Net architecture overview (adapted from Ronneberger et al., 2015 \[0\]). Each blue box corresponds to a multi-channel feature map. Arrows denote convolution, pooling, and up-sampling operations that together form the encoder and decoder structure.

The purpose of this Requirements Document is to define what the system will do, the conditions it must satisfy, and the constraints under which it will operate. It describes both the functional and non-functional requirements, explains how these requirements were elicited and analyzed, and identifies associated risks. The document also includes visuals, survey results, and structured specifications that guide implementation and testing.

Existing audio-separation frameworks such as Spleeter \[0\] and Demucs \[0\] achieve excellent results, but they depend on large pretrained models and proprietary datasets that limit control and experimentation. Their layers, loss functions, and training processes are already defined, leaving little room to adjust or understand the behavior of the model during training. By designing and training our own network, we can analyze its performance, experiment with different configurations, and develop a system that reflects our own design choices.

Although projects like Spleeter and Demucs are open source, they are optimized for production use rather than flexibility. Retraining or modifying them requires large datasets, extensive GPU resources, and specialized dependencies. Our goal is to replicate the core process in a simpler, reproducible form that we can run and evaluate using the high-performance computing resources provided by Oregon State University.

This problem matters to developers and audio engineers who want more insight and control over how deep-learning systems interpret sound. It also matters to anyone working with machine learning in creative or research contexts who wants to understand model behavior rather than simply apply existing pretrained solutions. Our team’s survey of 20 producers, DJs, and engineers showed that most valued control, quality, and reproducibility over raw processing speed.

The goal of this project is to design and train a reliable model that separates mixed audio into distinct source stems and to build a command-line application that performs this task effectively. The model will be implemented in PyTorch \[0\] using a simplified U-Net architecture. It will accept standard audio files and output separate tracks for vocals and instrumentals, forming the project’s minimum viable product.

Stretch goals include expanding to multi-stem separation such as vocals, drums, bass, and accompaniment, creating a simple graphical or web interface, and exploring text-based control that can modify or recombine stems.

By developing this system from scratch, our team will gain practical experience with deep-learning model construction, optimization, and evaluation while producing a usable application. The finished product will demonstrate that our team can design, train, and deploy a functioning AI system from the ground up.

# Elicitation/Research

To define the project requirements, our team conducted both primary and secondary research combining user surveys, analysis of open-source frameworks, review of relevant literature, and consultation with Oregon State University’s High-Performance Computing (HPC) department.

## DJ & Producer Stem Separation Survey

Elicitation focused on one primary user group: people actively involved in music production and audio processing, including producers, DJs, and engineers. The survey responses provided insight into what these users value in stem-separation tools, what frustrates them, and what limitations remain in existing options.

We distributed a fourteen-question online survey titled **DJ & Producer Stem Separation Survey**, which received 20 responses. Participants included hobbyist producers (35%), professional engineers (25%), students in audio-related fields (25%), and others such as DJs or sound designers (15%). Questions covered workflow preferences, desired features, and current challenges.

### **User Stem Separation Usage By Percentage**

![][image2]

**Figure 2\.** Frequency of stem-separation tool usage among respondents (n \= 20). 42% use them occasionally, 32% often, 21% never, and 5% for almost every track.

### 

### **Preferred platform for music production tools**

![][image3]

**Figure 3\.** Preferred platform for music-production tools (n \= 20). Most respondents (75%) favored desktop applications over browser-based tools (10%) or no preference (15%).

The most frequently cited programs were Spleeter, Demucs, Open-Unmix, Moises, LALAL.AI, Ultimate Vocal Remover (UVR), and X-Minus Pro. We identified Spleeter \[0\], Demucs \[0\], and Open-Unmix \[0\] as the most relevant for comparison because they are open-source, academically documented, and form the basis of many commercial derivatives.

### **Desired Features Ranked By Count**

**![][image4]**

**Figure 4\.** Features most desired in stem-separation tools. High separation accuracy, ease of use, and multi-format export ranked as top priorities.

Survey results showed clear trends. About 80% of respondents were dissatisfied with the lack of control or flexibility in existing tools. Around 70% wanted some ability to adjust model behavior to better suit their own material, and 55% cited inconsistent results across genres. Nearly half pointed to the high cost of commercial services or required hardware as a major limitation.

### **Preference for speed vs. quality**

![][image5]

**Figure 5\.** Respondent preferences for processing trade-offs. Half preferred slower but higher-quality separation, while the remainder favored balanced performance.

### **Importance of Retaining Original Sound Fidelity**

![][image6]

**Figure 6\.** Average importance rating for maintaining the original audio quality after separation (0 \= Not important, 10 \= Extremely important). Mean \= 9.0 (n \= 20).

### **Stem Type Ranked By Importance**

![][image7]

**Figure 7\.** Relative importance of different musical components during separation. Vocals and drums were rated most essential, while pads and synths ranked lower.

These findings helped refine our engineering objectives: to build a controllable, high-quality system that prioritizes accuracy and audio fidelity over throughput.

### Typical workflows using stem-separation tools

![][image8]

**Figure 8\.** Common workflows involving stem separation. Music production and remixing were the most frequent contexts, followed by sampling and DJ performance.

We reviewed published work describing current approaches to source separation, including *U-Net: Convolutional Networks for Biomedical Image Segmentation* by Ronneberger et al. \[0\], *Wave-U-Net: A Multi-Scale Neural Network for End-to-End Audio Source Separation* by Stoller et al. \[0\], and *Music Source Separation in the Waveform Domain* by Défossez et al. \[0\]. These studies guided our decision to implement a simplified U-Net architecture in PyTorch \[0\] that we can fully configure and train.

We also evaluated open datasets such as MUSDB18 HQ \[0\] and Slakh 2100 \[0\] to confirm their suitability for training and testing. To manage computation, we met with OSU’s College of Engineering HPC department to review cluster resources. The university’s HPC environment provides distributed GPU nodes, SLURM job scheduling, and Open MPI support \[0\]. Documentation on module management, job submission, and performance optimization \[0\] was reviewed to ensure efficient, reproducible runs. Leveraging the HPC infrastructure allows us to train larger models and maintain controlled, verifiable results within our academic constraints.

### **Interest In Text-to-audio (Stretch-goal) Features**

![][image9]

**Figure 9\.** Interest in text-to-audio or prompt-based stem-modification features. Nearly 80% expressed interest in using text prompts such as “make vocals more electronic” or “add warmth to drums.”

### 

### **Summary of Survey Results**

| Observation | Finding | Implication for Requirements |
| :---: | ----- | ----- |
| Most desired output | 70% of respondents want simple vocal \+ instrumental separation; 25% prefer multi-stem (vocals, drums, bass, others); 5% undecided. | Core release will support two-stem separation; multi-stem is a stretch goal. |
| Control and adaptability | 80% reported frustration with limited customization and lack of control or fixed settings of current stem-separation tools. | Users want greater flexibility over how separation behaves, such as adjustable parameters or processing options that better suit different tracks and genres. |
| Interface preference | 75% prefer desktop (Windows/Mac app), 10% prefer web-based, 0% prefer mobile, 15% no preference. | CLI is our priority interface; desktop GUI before web UI may be considered later. |
| Speed vs. quality | 75 % prefer slower but higher-quality output; 25% in-between. | Optimize for clarity rather than real-time throughput. |
| Licensing and cost concerns | 45% cited licensing or subscription cost barriers in existing tools. | Use only open-licensed datasets and libraries. |

**Table 1\.** Summary of major findings from user survey.

The 20-response survey and related research clarified the project’s technical direction. Respondents favored a straightforward two-stem workflow (vocals \+ instrumentals) running on a desktop platform. The team decided to implement the initial version as a command-line tool for simplicity and testing efficiency, with a possible desktop platform or web app as a stretch goal. Accuracy, fidelity, and control mattered more than raw speed or visual polish. These findings set the project’s main target: to deliver a reproducible, configurable CLI-based separation system that performs reliably and supports deeper experimentation with model design and evaluation.

Secondary analysis of open frameworks (Spleeter, Demucs, Open-Unmix) and datasets (MUSDB18 HQ, Slakh 2100\) confirmed the technical feasibility of this approach. Survey feedback also helped define usability expectations, runtime flexibility, and documentation requirements for the interface.

The elicitation phase concluded with these priorities:

1. Deliver a two-stem model as the initial milestone.  
2. Defer optional multi-stem, GUI, and NLP-based features to later development phases.

These results directly informed our organizational analysis in the next section.

General description of the elicitation or research (requirements gathering) process. Relate your more important findings, and also where some of your information may be missing or incomplete. This is important to know, because it leads to questions that can be sent to your Project Partner (PP

**You can introduce any of your team’s Activity \- Requirements assignment outputs here if you will also use them in the Organization / Analysis section below.**

***Aim for 1-3 pages. Include visuals as appropriate.***

# Organization / Analysis

The information gathered from surveys, literature, and project discussions was analyzed to group requirements logically and connects user needs with system functionality and technical limits.

This analysis considered two main perspectives. The first is the perspective of external users such as audio engineers, producers, and DJs who need a practical and reliable tool to separate songs into stems for remixing, sampling, or performance. Their feedback guided our choices for input formats, output quality, and workflow simplicity.

The second perspective is our development team. The main goal of this Senior Design Project is to strengthen our technical ability by implementing, training, and testing a neural network completely from scratch. Through this process, we will learn the full cycle of an AI system from data preprocessing and architecture design to training behavior and inference.

Together these perspectives help keep the project balanced between usability and technical understanding. The user view keeps the project practical, while the team view ensures that we build and verify every part ourselves.

The project scope is narrow and focused on a single clear goal. The deliverable for this phase is a working command-line program that separates a mixed audio track into two stems, vocals and instrumentals, using a neural network implemented in PyTorch. We chose a U-Net style model because it is simple, effective, and well suited for source separation.

Stretch goals will only be explored after the two-stem CLI is complete. These may include multi-stem models, a basic web interface, or experiments with NLP models to modify and rebuild separated stems.

The following items are out of scope for this term: commercial-grade polish, cloud or production deployment, pretrained weights, proprietary datasets, and any feature beyond what is needed for accurate two-stem separation through the CLI.

### Functional Requirements

### Non-Functional Requirements

### Stretch Goals

### Risk Analysis

The following risks were identified through team discussions, survey findings, and review of related open-source projects. Each risk is ranked by its potential impact and likelihood, along with the planned mitigation strategy.

| Risk | Impact | Likelihood | Mitigation Strategy |
| ----- | :---: | :---: | ----- |
| Team Communication & Coordination | High | High | Maintain weekly meetings, establish boundaries, expectations and standards for shared documentation and coding; rotating task ownership to maintain accountability and balance role sharing. |
| Scope Creep & Prioritization | Medium | High | Freeze further development after core deliverables completed; keep stretch goals task logged separately. |
| Schedule Management | High | Medium | Use Trello for task tracking; prioritize two-stem CLI before optional features. |
| Model overfitting or training divergence | High | Medium | Implement validation split, dropout layers, and early stopping; monitor loss curves. |
| Dataset licensing or corruption | Medium | Low | Use open datasets (MUSDB18 HQ, Slakh 2100), verify file integrity via SHA-256. |
| Dependency or environment incompatibility | Medium | Low | Maintain pinned versions in requirements.txt. Use Python venv environments. |
| GPU or compute resource availability | Medium | Low | Schedule HPC jobs early. Use checkpoints and smaller test sets to avoid reruns. |

**Table 2\.** Risk analysis and mitigation strategies for AI Stem Separation project.

The team will maintain clear communication standards and mutual accountability to ensure consistent progress and timely completion of deliverables.

This is where you begin to logically organize the information you've gathered, and attempt to make connections, models, and generalizations. Artifacts from this stage could include discussion, diagrams, flow charts, user stories, or even just listings of entities like user or data types. 

A few examples (feel free to come up with your own):

* **Data Entities / Data Flows.** If your application may have common entities (models) or data flows or processing, you could introduce that.  
* **User Experience Flowchart**. Is UX an important part of your app? Depict the path(s) that users will experience when using the system. (Think screens and process, not architecture / information flow.)  
* **Non-Goals**. What are some things the system will not do? This will help define the scope of the project.  
* **Non-functional Requirements.** Are there cost or performance criteria or aspects of the user-experience UX that are important considerations of your project?   
* **Use Case Diagram**. Use the UML convention.  
* **Risk Analysis.** Which parts of the project are inherently risky and why? How does this influence the relative importance of various Requirements?  
* **ANY of your Activity \- Requirements outputs could feature here (if applicable).**

Briefly discuss logical connections between any of the above information. Will your UX influence your data flows? Will your User Stories rely on common information? Will your User Emotional Objectives be influenced by Non-functional Requirements? What are common elements of your solutions?

***Aim for 2-4 pages. Use visuals if appropriate.***

# Detailed Specification

1. Introduction  
   1. **Project Purpose**: To separate mixed audio files into individual instrument stems (vocals, backing tracks) using a trained machine learning model, enabling musicians and producers to remix, study, and repurpose existing audio content.  
   2. **Project Scope**: The proposed project shall be capable of personal application with standalone usage and commercial application in audio pipeline systems. The project shall support common audio formats.  
   3. **Project Overview**  
      1. **Context**: The project will consist of a program running on a local computer with a command line interface and a processing backend utilizing a trained ML model.  
      2. **Description**:The users shall specify an audio file path. The project shall place separated vocal and backing track stems in a newly created directory within the original file’s directory.  
2. Overall Description  
   1. Product Perspective:  
      1. **Delivery**: Project is accessed through a Command Line Interface (CLI)  
   2. Product Features: (Adapted from Austin’s *Three P’s*)  
      1. **File locating**: Users will be able to specify the path of a song file for the program to process.  
      2. **Track isolation**: The program will analyze the song and isolate the vocals from the backing track or instrumental track.  
      3. **Stem delivery system**: Stems will be stored in separate audio files and stored in a newly created directory in the same folder as the original song file.  
      4. **Target directory specification**: User may specify path to target directory for stem output.  
      5. **Help information**: An unrequired \-h argument will print help information to the terminal.  
      6. **Progression status display**: A display describing the state of the program and its progression through execution will be displayed on screen.  
   3. **Operating Environment**:  
      1. **Deployment Mode**: Local execution on user machines.  
      2. **Hardware Requirements** \*\*\*\*\[WAITING ON RESEARCH\]\*\*\*  
         1. Processor:  
         2. GPU:  
         3. RAM:  
   4. **Design and Implementation Constraints**:  
      1. Processing time:   
      2. Hardware:   
3. Assumptions and Dependencies  
   1. **User Capabilities**: Assume users are relatively familiar with following installation instructions from a Github repository. No programming experience is required.  
   2. **Input File Formats**: Assume input files will be in standard formats (MP3, FLAC, WAV)  
4. System  
   1. \[Placeholder: We need to complete and compile research on what we will be definitively using moving forward\]  
5. User Stories  
   1. \[Placeholder: Need to complete and compile research to begin iterative user stories step\]  
   2. \[INSERT USER STORIES HERE\]

**This is a more detailed description of *some* of the requirements; organized with numerical headings.**

**NOTE: Not everything should go in this section\!** Reserve this section for parts and details of the system that you feel have not yet been fully described elsewhere, but that are very important for your project. For instance, if the functioning of a backend process, algorithm, model, system, or part of the UI needs more description, then it goes here. 

For example:

1. Project Booth Detail (See Appendix III \- System UI \- Project Booth)  
   1. Team banner \- The team banner shall be presented in a low-res (but still reasonably clear) form on the booth wall behind the project team.   
      1. A HUD interface will allow the user to view a high-res version of the banner (poster) on a click.  
   2. Booth HUD Interface  \- Team and project name will appear at the front of the booth.   
      1. A HUD interface will appear once the user's avatar approaches within a radius of the booth.  
      2. The HUD will allow the attendee to view detailed team info, chat with the team, and sign up for zoom.

And so on like this for any part of the system that needs more specification. Note that Google Docs makes it very easy to create the numbered scheme by selecting a numbered list and indenting at various levels.

***Aim for 2-4 pages. Use visuals if appropriate.***

# Conclusion

![][image10]

Discuss the overall implications of the requirements, and how project risks and other issues will be addressed. How will gaps in the requirements (tbd's) be addressed during development? Does anything need to be said about deployment, maintenance, support?

Meme (optional)

***Single page at most. Aim for 3-5 paragraphs.*** 

# 

# Q / A Section

Numbered list of Q/A for the requirements. Initially populate with any questions you may have. Your Project Partner (or the Instructional Staff) can help answer these.

# 

# Appendices (supporting material or documents related to your requirements)

* **Notes from meetings with your PP (typed).**  
* **Listings of resources, such as data repos for training a NN, libraries, or other.**  
* **Other outputs or visuals from your Activity \- Requirements could go here (if applicable)**

# 

# References

\[1\] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” *arXiv preprint* arXiv:1505.04597, 2015\. \[Online\]. Available: [https://arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)

\[2\] Deezer Research, “Spleeter: Source Separation Library,” GitHub, 2019\. \[Online\]. Available: [https://github.com/deezer/spleeter](https://github.com/deezer/spleeter)

\[3\] A. Défossez, “Demucs: Music Source Separation in the Waveform Domain,” GitHub, 2024\. \[Online\]. Available: [https://github.com/adefossez/demucs](https://github.com/adefossez/demucs)

\[4\] SigSep, “Open-Unmix: A Reference Implementation for Music Source Separation,” GitHub, 2023\. \[Online\]. Available: [https://github.com/sigsep/open-unmix-pytorch](https://github.com/sigsep/open-unmix-pytorch)

\[5\] D. Stoller, S. Ewert, and S. Dixon, “Wave-U-Net: A Multi-Scale Neural Network for End-to-End Audio Source Separation,” *arXiv preprint* arXiv:1806.03185, 2018\. \[Online\]. Available: [https://arxiv.org/abs/1806.03185](https://arxiv.org/abs/1806.03185)

\[6\] A. Défossez, N. Usunier, L. Bottou, and F. Bach, “Music Source Separation in the Waveform Domain,” *arXiv preprint* arXiv:1911.13254, 2019\. \[Online\]. Available: [https://arxiv.org/abs/1911.13254](https://arxiv.org/abs/1911.13254)

\[7\] A. Paszke *et al.*, “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in *Proc. 33rd Conf. on Neural Information Processing Systems (NeurIPS 2019\)*, Vancouver, Canada, 2019\. \[Online\]. Available: [https://arxiv.org/abs/1912.01703](https://arxiv.org/abs/1912.01703)

\[8\] Z. Rafii, F.-R. Stöter, S. Liutkus, A. M. Lagrange, and F. Font, “MUSDB18-HQ: An Uncompressed Version of MUSDB18—A Corpus for Music Source Separation,” *Zenodo*, 2019\. doi: 10.5281/zenodo.3338373. \[Online\]. Available: [https://zenodo.org/record/3338373](https://zenodo.org/record/3338373)

\[9\] E. Manilow, G. Wichern, P. Seetharaman, and J. Le Roux, “Cutting Music Source Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity,” in *Proc. IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA 2019\)*, Oct. 2019, pp. 45–49. \[Online\]. Available: [https://arxiv.org/abs/1909.08494](https://arxiv.org/abs/1909.08494)

\[10\] Oregon State University College of Engineering, “High-Performance Computing Resources,” OSU Information Technology Services, 2025\. \[Online\]. Available: [https://it.engineering.oregonstate.edu/hpc](https://it.engineering.oregonstate.edu/hpc)

\[11\] Oregon State University College of Engineering, “SLURM Job Submission and Open MPI Guide,” OSU Information Technology Services, 2025\. \[Online\]. Available: [https://it.engineering.oregonstate.edu/hpc/slurm-howto](https://it.engineering.oregonstate.edu/hpc/slurm-howto)

\[12\] Oregon State University College of Engineering, “HPC Optimization and Data Storage Options,” OSU Information Technology Services, 2025\. \[Online\]. Available: [https://it.engineering.oregonstate.edu/hpc/optimize](https://it.engineering.oregonstate.edu/hpc/optimize)
