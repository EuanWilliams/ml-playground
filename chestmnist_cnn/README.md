## ChestMNIST-CNN
- ChestMNISTCNN is a simple Convolutional Neural Network based multi-label image classifier implemented in PyTorch.
- It is trained on the ChestMNIST dataset of different chest scan imagery.


![test_image.png](dataset/test_image.png)


## Results

### Iteration 2
- First proper iteration.
- 5 convolutional layers - identical to eurosatcnn.
- Batch size 64.
- Heavily overfit during training, best model at epoch 9.
- Model results very poor.
- Overall:
    - Precision: 19.68%
    - Recall: 24.37%
    - F1: 19.11%

![f1_per_class.png](models/chestmnist_cnn_it_2/evaluation/f1_per_class.png)

### Iteration 4
- Same architecture as iteration 2.
- Increased batch size to 256
- Increased learning rate from 0.001 to 0.004
- Trained for 16 epochs, but best model still from epoch 9.
- Model results still poor, similar to iteration 2.
- Overall:
  - Precision: 18.27%
  - Recall: 28.84%
  - F1: 20.61%
  
![f1_per_class.png](models/chestmnist_cnn_it_4/evaluation/f1_per_class.png)
