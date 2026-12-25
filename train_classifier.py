"""OPTIONAL STEP A - train both classifiers; writes accuracy.json. Needs a GPU ideally.
Usage: python3 train_classifier.py path/to/PlantVillage   (one folder per class)"""
import json, sys
import numpy as np, tensorflow as tf
tf.keras.utils.set_random_seed(0)

kw = dict(image_size=(224, 224), batch_size=32, seed=0, validation_split=0.2)
train = tf.keras.utils.image_dataset_from_directory(sys.argv[1], subset="training", **kw)
rest = tf.keras.utils.image_dataset_from_directory(sys.argv[1], subset="validation", **kw)
n = len(train.class_names); half = rest.cardinality() // 2
val, test = rest.take(half), rest.skip(half).cache()
print("classes:", n, "images:", len(train.file_paths) + len(rest.file_paths))

def fit(builder):
    base = builder(input_shape=(224, 224, 3), include_top=False, weights="imagenet", pooling="avg")
    base.trainable = False
    model = tf.keras.Sequential([base, tf.keras.layers.Dropout(0.2),
                                 tf.keras.layers.Dense(n, activation="softmax")])
    for lr, unfreeze in ((1e-3, False), (1e-4, True)):
        base.trainable = unfreeze
        model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", ["accuracy"])
        model.fit(train, validation_data=val, epochs=30, callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return model

small = fit(tf.keras.applications.MobileNetV3Small)
large = fit(tf.keras.applications.MobileNetV3Large)

conv = tf.lite.TFLiteConverter.from_keras_model(small)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([x[:1]] for x, _ in train.take(200))
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
blob = conv.convert(); open("model_int8.tflite", "wb").write(blob)

it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
ok = total = 0
for x, y in test.unbatch():
    it.set_tensor(i, x[None].numpy().astype(np.float32)); it.invoke()
    ok += int(it.get_tensor(o).argmax() == int(y)); total += 1
json.dump(dict(local_int8=ok/total, cloud=float(large.evaluate(test)[1]),
               size_mb=len(blob)/1e6, test_images=total), open("accuracy.json", "w"))
