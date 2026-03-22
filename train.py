import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import ModelCheckpoint
from mask_detector import build_model


def train(dataset_dir='dataset', epochs=5, batch_size=32, model_out='mask_detector.h5'):
    """Train a mask/no-mask classifier using a directory with 'train/with_mask', 'train/without_mask',
    and optionally 'val/with_mask', 'val/without_mask' subfolders.
    """
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')

    train_aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15,
                                   width_shift_range=0.2, height_shift_range=0.2, shear_range=0.15,
                                   horizontal_flip=True, fill_mode='nearest', preprocessing_function=None)

    val_aug = ImageDataGenerator()

    target_size = (224, 224)

    train_gen = train_aug.flow_from_directory(train_dir, target_size=target_size, batch_size=batch_size, class_mode='binary')

    if os.path.isdir(val_dir):
        val_gen = val_aug.flow_from_directory(val_dir, target_size=target_size, batch_size=batch_size, class_mode='binary')
    else:
        val_gen = None

    model = build_model(input_shape=(224, 224, 3))

    checkpoint = ModelCheckpoint(model_out, monitor='val_loss' if val_gen else 'loss', save_best_only=True, verbose=1)

    model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=[checkpoint])

    # Save final model
    model.save(model_out)


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset', help='Dataset root folder')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--out', default='mask_detector.h5')
    args = p.parse_args()

    train(dataset_dir=args.data, epochs=args.epochs, batch_size=args.batch, model_out=args.out)
