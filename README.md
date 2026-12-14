# DripWise: TinyML smart irrigation on ESP32
*Water the field only when the soil asks* (SDG 6)

A small neural network runs **on the ESP32** and decides **pump ON / OFF** from soil moisture, temperature and humidity.

![hardware](results/hardware.jpg)

## Results (2,462 test rows, pump ON/OFF)
| Method | Accuracy |
|---|---|
| Fixed timer (simulated) | 53.2% |
| Moisture threshold | 61.3% |
| Neural network, float | 93.3% |
| Neural network, int8 (deployed) | 93.0% |

int8 model: 3,080 bytes (float: 3,180 bytes). On the ESP32: about 0.3 ms per decision, 884 bytes of tensor arena.

## Folders
- `notebook/` training notebook with outputs, feature check
- `model/` `dripwise_int8.tflite`, C header, scaling values
- `firmware/` Arduino sketch (ESP32 Dev Module, esp32 core 2.0.17)
- `results/` plots and hardware photo
- `data/` dataset
- `slides/` presentation

## Wiring
| Part | ESP32 |
|---|---|
| OLED SDA / SCL | GPIO21 / GPIO22 |
| DHT22 data / ground | GPIO4 / GPIO25 |
| Soil sensor power / signal | GPIO32 / GPIO34 |
| Relay IN | GPIO26 |

Libraries: TensorFlowLite_ESP32, Adafruit SSD1306, Adafruit GFX, DHT sensor library.

## Limitation
The relay does not yet switch the pump automatically (5 V relay, 3.3 V ESP32 signal). The pump is tested and switched by hand.

## Acknowledgements
- Dataset: *Smart Agriculture Dataset* by Chaitanya Gopidesi, Kaggle, Apache 2.0
- TensorFlow / TensorFlow Lite Micro and the Arduino libraries listed above
- Code and documents developed with help from Claude (AI assistant)
