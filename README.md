<div align="center">
<h1> Dual-Domain Synergistic Consistency Framework for Semi-Supervised Medical Image Segmentation </h1>
</div>

 Despite alleviating ann· otation bottlenecks in medical image segmentation, semi-supervised co-training frameworks often suffer from rigid data augmentations and confirmation bias near ambiguous boundaries. To address this, we propose a novel Dual-Domain Synergistic Consistency Framework. 
At the input level, our Adaptive Frequency Component Exchange (AFCE) module dynamically learns content-aware soft masks in the complex frequency domain. 
This overcomes fixed-ratio spectral mixing to generate structurally coherent, diverse views. 
At the prediction level, our Uncertainty-Guided JSD Disagreement Regularization (UGDR) penalizes network consensus in teacher-derived uncertain regions, actively preserving decision boundary diversity to counteract confirmation bias.
Crucially, these components form a synergistic closed loop: AFCE diversifies input representations, while UGDR prevents premature consensus on these complex views, ensuring robust optimization.
Rigorous statistical evaluations on three 2D/3D clinical benchmarks (ACDC, PROMISE12, Left Atrium) demonstrate our framework establishes a new state-of-the-art. 
Notably, under extreme label-scarce regimes (e.g., 5\%), it significantly outperforms recent baselines, yielding highly precise and topologically complete anatomical delineations.

![image](framework.png)


## Dual-Domain Synergistic Consistency Framework for Semi-Supervised Medical Image Segmentation

## 1. Installation

```
conda create -n beta python=3.8
conda activate beta
pip install -r requirements.txt
```
## 2. Dataset
Data could be got at [ACDC]()、[LAheart]() and [promise12]().

```
├── ./train_ACDC
├── ./train_LA
├── ./train_promise12
├── ./data
    ├── [ACDC]
        ├── [data]
        ├── test.list
        ├── train_slices.list
        ├── train.list
        └── val.list
    ├── [promise12]
        ├── CaseXX_segmentation.mhd
        ├── CaseXX_segmentation.raw
        ├── CaseXX.mhd
        ├── CaseXX.raw
        ├── test.list
        └── val.list
    ├── [LA]
        ├──[data]
           ├──[2018LA_Seg_Training_Set]
              ├──[0RZDK210BSMWAA6467LU]
                 ├──[mri_norm2.h5]
              ├──[1D7CUD1955YZPGK8XHJX]
                 ├──[mri_norm2.h5]
              ├──...
```

## 3. Usage
**To train a model**
```
├──ACDC_train_label_7:
    cd train_ACDC
    python ddsc_label7.py

├──ACDC_train_label_3:
    cd train_ACDC
    python ddsc_label3.py

├──LA_heart:
   cd train_LA
   python ddsc_la——heart.py

├──promise12:
  cd train_promise12
  python train_promise12_bcp_ddsc.py


``` 
**To test a model**

if you want to test, you can follow the code below.

**Note**: For LA_Heart, the dataset is split into training and validation only. We report the averaged results on the validation sets of the two random splits.This is to follow the article [SSNet](https://github.com/ycwu1997/SS-Net).

```
python test_ACDC_ddsc.py  # for ACDC testing
python test_LA_Heart_ddsc.py #for LA_Heart testing
python test_PROMISE12.py  # for PROMISE12 testing
```

## Acknowledgements
Our code is largely based on [SSL4MIS](https://github.com/HiLab-git/SSL4MIS), [BCP](https://github.com/DeepMed-Lab-ECNU/BCP), [SSNet](https://github.com/ycwu1997/SS-Net),and [ABD](https://github.com/chy-upc/ABD). Thanks for these authors for their valuable work, hope our work can also contribute to related research.


**Email:** banquetttt6@gmail.com
