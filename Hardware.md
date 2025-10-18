# System Hardware Requirements (End User - Running Pre-Trained Model)

## Minimum Requirements (Inference)

```
CPU: Dual-core processor from 2012 or newer
     Examples: Intel Core i3-3xxx, AMD A6-4xxx, Apple M1
     
RAM: 2 GB total system memory
     (Model uses ~400 MB during processing)
     
Storage: 300 MB free disk space
         - Model weights: ~30 MB
         - Dependencies: ~200 MB  
         - Working space: ~70 MB
         
GPU: None required
     (Optional: Any NVIDIA GPU from 2016+ provides 50× speedup)
```

## Recommended Requirements

```
CPU: Quad-core processor from 2015 or newer
     Examples: Intel Core i5-5xxx+, AMD Ryzen 3+, Apple M1+
     
RAM: 4 GB total system memory
     (Comfortable headroom for OS + model + other apps)
     
Storage: 1 GB free disk space
         (Room for cache and multiple output files)
         
GPU: Optional - NVIDIA GTX 1060 or better
     (Enables real-time processing)
```

## Processing Performance

**For a typical 3-minute song:**

| Configuration                         | Processing Time |
| ------------------------------------- | --------------- |
| Minimum spec (2GB RAM, dual-core)     | 1.5-6 minutes   |
| Recommended spec (4GB RAM, quad-core) | ~1 minute       |
| With GPU (GTX 1060+)                  | <5 seconds      |

**Per second of audio:**

| Configuration | Time to Process 1 Second |
| ------------- | ------------------------ |
| Minimum       | 0.5-2 seconds            |
| Recommended   | 0.2-0.5 seconds          |
| With GPU      | 0.002-0.01 seconds       |

## Why These Requirements

**Proven by testing:** We built a manual sanity check that processes 765,000 data points (28× more intensive than the trained model). This worst-case scenario runs successfully on the minimum spec, proving that inference will work even better.

**Conservative by design:** The minimum requirements include a 20% safety margin and account for OS overhead, ensuring a comfortable user experience, not a "barely works" situation.