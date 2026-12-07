## ChestMNIST-CNN
- ChestMNISTCNN is a simple Convolutional Neural Network based multi-label image classifier implemented in PyTorch.
- It is trained on the ChestMNIST dataset of different chest scan imagery.

![test_image_0.png](dataset/test_image_0.png)![test_image_1.png](dataset/test_image_1.png)![test_image_2.png](dataset/test_image_2.png)![test_image_3.png](dataset/test_image_3.png)![test_image_4.png](dataset/test_image_4.png)![test_image_5.png](dataset/test_image_5.png)![test_image_6.png](dataset/test_image_6.png)![test_image_7.png](dataset/test_image_7.png)![test_image_8.png](dataset/test_image_8.png)![test_image_9.png](dataset/test_image_9.png)

### TODO:
- Update threshold tuning script to run inference once.
- Implement AUROC in test script.
- Test adding more dropout layers after conv 3 and 4
- Test with AdamW
- Augmentation

## Results
Below are the results of each of the best iterations of the model.

### Iteration 2
- First proper iteration.
- Image size at 64x64.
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
- Image size at 64x64.
- Increased batch size to 256
- Increased learning rate from 0.001 to 0.004
- Trained for 16 epochs, but best model still from epoch 9.
- Model results still poor, similar to iteration 2.
- Overall:
  - Precision: 18.27%
  - Recall: 28.84%
  - F1: 20.61%
  
![f1_per_class.png](models/chestmnist_cnn_it_4/evaluation/f1_per_class.png)
