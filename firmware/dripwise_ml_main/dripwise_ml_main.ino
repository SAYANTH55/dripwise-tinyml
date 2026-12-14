// DripWise: the trained neural network decides when to water.
// Inputs: soil moisture, temperature, humidity. Output: pump ON / OFF.
// Relay IN->GPIO26, VCC->5V, GND->GND. The blue LED (GPIO2) mirrors the pump.
// Soil sensor: red->GPIO32, black->GND, yellow->GPIO34. DHT22 out->GPIO4, DHT22 ground->GPIO25.
// OLED: SCK->GPIO22, SDA->GPIO21

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"   // the int8 model made in the training notebook

#define DHT_PIN 4
#define SOIL_POWER_PIN 32
#define SOIL_PIN 34
#define PUMP_LED 2
#define DHT_GND_PIN 25   // held LOW: ground for the DHT22 (frees a GND pin for the relay)
#define RELAY_PIN 26

// calibration: raw reading in dry air, and in water
const int SOIL_DRY = 2960;
const int SOIL_WET = 1215;   // measured in water

DHT dht(DHT_PIN, DHT22);
Adafruit_SSD1306 display(128, 64, &Wire, -1);

int soilRaw = SOIL_DRY, soilPct = 0;
float temp = NAN, hum = NAN;
unsigned long lastSoil = 0, lastDht = 0, showStart = 0;

// a water drop, tip at (cx, top); filled from the bottom up to "pct"
void drawDrop(int cx, int top, int r, int pct) {
  int neck = 2 * r;                       // height of the pointed part
  int total = neck + r;
  int level = total - (total * pct) / 100;
  int prev = 0;
  for (int y = 0; y <= total; y++) {
    int w;
    if (y < neck) w = (r * y) / neck;
    else w = (int)(sqrt((float)(r * r - (y - neck) * (y - neck))) + 0.5);
    if (y >= level) display.drawFastHLine(cx - w, top + y, 2 * w + 1, SSD1306_WHITE);
    else {                                 // outline only
      int step = max(1, abs(w - prev));
      display.drawFastHLine(cx - w, top + y, step, SSD1306_WHITE);
      display.drawFastHLine(cx + w - step + 1, top + y, step, SSD1306_WHITE);
    }
    if (y == total) display.drawFastHLine(cx - w, top + y, 2 * w + 1, SSD1306_WHITE);
    prev = w;
  }
}

// big animated face. It moves fast so it looks alive.
void drawFace(int cx, int cy, bool happy, unsigned long now) {
  int bob = ((now / 180) % 2) ? 1 : 0;                 // gentle bouncing
  cy += bob;
  display.drawCircle(cx, cy, 27, SSD1306_WHITE);
  display.drawCircle(cx, cy, 26, SSD1306_WHITE);

  unsigned long b = now % 1200;                        // double blink
  bool blink = b < 90 || (b > 200 && b < 290);
  int look = (int)((now / 700) % 4);                   // eyes glance around
  int gaze = (look == 1) ? 2 : (look == 3) ? -2 : 0;
  for (int dx = -10; dx <= 10; dx += 20) {
    if (blink) {
      display.fillRect(cx + dx - 5, cy - 8, 11, 2, SSD1306_WHITE);
    } else {
      display.fillCircle(cx + dx, cy - 7, 6, SSD1306_WHITE);
      display.fillCircle(cx + dx + gaze, cy - 7, 2, SSD1306_BLACK);
    }
  }

  if (happy) {                                         // laughing mouth
    int open = ((now / 150) % 2) ? 8 : 5;
    for (int x = -12; x <= 12; x++) {
      int depth = open - (x * x * open) / 144;
      display.drawFastVLine(cx + x, cy + 8, depth + 1, SSD1306_WHITE);
    }
  } else {                                             // trembling frown
    int shake = ((now / 100) % 2) ? 1 : 0;
    for (int x = -11; x <= 11; x++) {
      int y = cy + 9 + shake + (x * x) / 17;
      display.drawPixel(cx + x, y, SSD1306_WHITE);
      display.drawPixel(cx + x, y + 1, SSD1306_WHITE);
    }
    for (int side = -1; side <= 1; side += 2) {        // two quick tears
      int fall = (now / 18 + (side > 0 ? 12 : 0)) % 26;
      int x = cx + side * 16, y = cy + fall - 1;
      display.fillCircle(x, y, 2, SSD1306_WHITE);
      display.drawPixel(x, y - 3, SSD1306_WHITE);
    }
  }
}

// water drops racing down the right side
void drawFallingDrops(unsigned long now) {
  for (int i = 0; i < 3; i++) {
    int x = 66 + i * 9;
    int y = (now / 9 + i * 25) % 70 - 6;
    display.fillCircle(x, y, 2, SSD1306_WHITE);
    display.drawFastVLine(x, y - 5, 4, SSD1306_WHITE);
  }
}

// text in the middle of the screen
void centred(const char *text, int y, int size) {
  display.setTextSize(size);
  display.setCursor(max(0, (128 - (int)strlen(text) * 6 * size + size) / 2), y);
  display.print(text);
}

// one really big value per screen
void bigPage(const char *title, const char *value) {
  centred(title, 0, 2);
  int size = strlen(value) <= 4 ? 5 : 4;
  centred(value, size == 5 ? 24 : 27, size);
}

// The OLED pins are not soldered and can lose contact. Ask the screen if it is
// still there, and set it up again when it comes back.
bool screenOk() {
  static bool connected = true;
  static unsigned long lastCheck = 0;
  if (millis() - lastCheck < 300) return connected;
  lastCheck = millis();
  Wire.beginTransmission(0x3C);
  bool answers = Wire.endTransmission() == 0;
  if (answers && !connected) {
    display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
    display.setTextColor(SSD1306_WHITE);
  }
  if (answers != connected) Serial.println(answers ? "SCREEN back" : "SCREEN lost");
  connected = answers;
  return connected;
}

// welcome window, t = 0..3000 ms: a drop falls, splashes, then the name appears
void welcomePage(unsigned long t) {
  if (t < 600) {
    drawDrop(64, -12 + (int)(t * 38 / 600), 5, 100);
  } else if (t < 1100) {
    int r = 4 + (t - 600) / 8;
    display.drawCircle(64, 41, r, SSD1306_WHITE);
    if (r > 16) display.drawCircle(64, 41, r - 16, SSD1306_WHITE);
  } else {
    centred("DripWise", 22, 2);
    centred("Water when it asks", 46, 1);
    drawDrop(64, 0 + (t / 150) % 3, 5, 100);        // small bobbing drop on top
  }
}

// Tested on this relay board: LOW switches it on, HIGH switches it off.
void setRelay(bool on) {
  digitalWrite(RELAY_PIN, on ? LOW : HIGH);
  pinMode(RELAY_PIN, OUTPUT);
}

// ---------- the neural network ----------
tflite::MicroInterpreter *interpreter = nullptr;
alignas(16) uint8_t arena[8 * 1024];
float confidence = 0;        // how sure the model is, 0..1
bool pumpOn = false;
bool decided = false;

bool setupModel() {
  static tflite::MicroErrorReporter reporter;
  const tflite::Model *model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;
  static tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  static tflite::MicroInterpreter it(model, resolver, arena, sizeof(arena), &reporter);
  if (it.AllocateTensors() != kTfLiteOk) return false;
  interpreter = &it;
  return true;
}

// runs the model once; fills p[] with the 3 class probabilities
bool predict(float moi, float t, float h, float p[kNumClasses]) {
  if (!interpreter) return false;
  float x[kNumFeatures] = {moi, t, h};
  TfLiteTensor *in = interpreter->input(0);
  for (int i = 0; i < kNumFeatures; i++) {
    float z = (x[i] - kMean[i]) / kStd[i];                    // same scaling as training
    int q = (int)roundf(z / kInputScale) + kInputZeroPoint;   // float -> int8
    in->data.int8[i] = constrain(q, -128, 127);
  }
  if (interpreter->Invoke() != kTfLiteOk) return false;
  TfLiteTensor *out = interpreter->output(0);
  for (int i = 0; i < kNumClasses; i++)
    p[i] = (out->data.int8[i] - kOutputZeroPoint) * kOutputScale;
  return true;
}

// ask the model; change the pump only after 3 answers in a row agree
void decide() {
  if (isnan(temp) || isnan(hum)) return;
  float p[kNumClasses];
  float moi = constrain(soilPct, 1, 100);     // the dataset's moisture scale is 1..100
  unsigned long t0 = micros();
  if (!predict(moi, temp, hum, p)) return;
  unsigned long us = micros() - t0;

  int best = 0;
  for (int i = 1; i < kNumClasses; i++) if (p[i] > p[best]) best = i;
  bool want = best == kPumpOnClass;

  static int agree = 0;
  if (!decided) { pumpOn = want; decided = true; }
  else if (want != pumpOn) { if (++agree >= 3) { pumpOn = want; agree = 0; } }
  else agree = 0;
  confidence = pumpOn ? p[kPumpOnClass] : 1.0f - p[kPumpOnClass];
  digitalWrite(PUMP_LED, pumpOn);
  setRelay(pumpOn);
  Serial.printf("ML: moisture %.0f temp %.1f hum %.1f -> p_irrigate %.2f, pump %s, %lu us\n",
                moi, temp, hum, p[kPumpOnClass], pumpOn ? "ON" : "OFF", us);
}

void setup() {
  Serial.begin(115200);
  pinMode(SOIL_POWER_PIN, OUTPUT);
  digitalWrite(SOIL_POWER_PIN, HIGH);
  Wire.begin(21, 22);
  setRelay(false);                 // pump off until the model has decided
  pinMode(DHT_GND_PIN, OUTPUT);
  digitalWrite(DHT_GND_PIN, LOW);
  dht.begin();
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) Serial.println("OLED not found");
  display.setTextColor(SSD1306_WHITE);
  pinMode(PUMP_LED, OUTPUT);
  if (!setupModel()) Serial.println("MODEL FAILED to load");
  else {
    Serial.printf("model %u bytes, arena used %u\n", model_tflite_len,
                  (unsigned)interpreter->arena_used_bytes());
    float tests[4][3] = {{5, 29, 62}, {50, 29, 62}, {80, 29, 62}, {100, 29, 62}};
    for (auto &c : tests) {                   // compare these with the computer
      float p[kNumClasses];
      predict(c[0], c[1], c[2], p);
      Serial.printf("test moi %.0f: %.2f %.2f %.2f\n", c[0], p[0], p[1], p[2]);
    }
  }
  showStart = millis();
}

void loop() {
  unsigned long now = millis();

  if (now - lastSoil >= 500) {
    lastSoil = now;
    long sum = 0;
    for (int i = 0; i < 20; i++) { sum += analogRead(SOIL_PIN); delay(2); }
    soilRaw = sum / 20;
    soilPct = constrain(map(soilRaw, SOIL_DRY, SOIL_WET, 0, 100), 0, 100);
    decide();
  }
  if (now - lastDht >= 2000) {
    lastDht = now;
    float t = dht.readTemperature(), h = dht.readHumidity();
    if (!isnan(t) && !isnan(h)) { temp = t; hum = h; }   // keep last good value
    Serial.printf("soil %d, wet %d %%, temp %.1f, humidity %.1f\n", soilRaw, soilPct, temp, hum);
    Serial.println(screenOk() ? "SCREEN ok" : "SCREEN not connected");
  }

  // screen show: welcome, face, three readings, then the decision
  unsigned long t = (now - showStart) % 20000;
  bool happy = !pumpOn;                 // the face follows the model
  char value[12];

  // if the soil suddenly gets wet or dry, jump straight to the face
  // (never cutting off the welcome window)
  static bool wasHappy = false;
  if (happy != wasHappy) {
    wasHappy = happy;
    if (t >= 3000) { showStart = now - 3000; t = 3000; }
  }

  display.clearDisplay();
  if (t < 3000) {
    welcomePage(t);
  } else if (t < 11000) {
    drawFace(30, 32, happy, now);
    if (happy) drawFallingDrops(now);
    // the drop sloshes up and down a little around the real level
    int wave = (int)(4 * sin(now / 90.0));
    drawDrop(108, 2, 14, constrain(soilPct + wave, 0, 100));
    display.setTextSize(1);
    display.setCursor(58, 54);
    if (!pumpOn) display.print("PUMP OFF");
    else if ((now / 300) % 2) display.print("PUMP ON");
    display.setCursor(108, 54); display.printf("%d%%", soilPct > 99 ? 99 : soilPct);
  } else if (t < 13000) {
    // the sensor's own number, really big, with the percentage under it
    centred("SOIL", 0, 2);
    snprintf(value, sizeof(value), "%d", soilRaw);
    centred(value, 20, 4);
    snprintf(value, sizeof(value), "WET %d%%", soilPct);
    centred(value, 50, 2);
  } else if (t < 15000) {
    if (isnan(temp)) snprintf(value, sizeof(value), "--");
    else snprintf(value, sizeof(value), "%.1fC", temp);
    bigPage("TEMP", value);
  } else if (t < 17000) {
    if (isnan(hum)) snprintf(value, sizeof(value), "--");
    else snprintf(value, sizeof(value), "%.0f%%", hum);
    bigPage("HUMIDITY", value);
  } else {
    centred("ML SAYS", 0, 2);
    centred(pumpOn ? "PUMP ON" : "PUMP OFF", 24, 2);
    snprintf(value, sizeof(value), "sure %.0f%%", confidence * 100);
    centred(value, 48, 2);
  }
  if (screenOk()) display.display();
  delay(10);
}
