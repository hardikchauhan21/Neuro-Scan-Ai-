from src.dataset import TumorDataset

train = TumorDataset(
    "merged_dataset/train"
)

print("Training images:",len(train))

image,label = train[0]

print(image.shape)

print(label)