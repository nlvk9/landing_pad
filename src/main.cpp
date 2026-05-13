#include <Arduino.h>
#include "esp_camera.h"
#include <Wire.h>
#include "Adafruit_VL53L0X.h"
#include <WiFi.h>
#include <WebServer.h>
#include "img_converters.h"

// ================= WIFI =================
const char *ssid = "BELL172";
const char *password = "77D226FD55EF";
WebServer server(80);

// ================= LASER =================
const int LASER_PIN = 12;

// ================= SENSOR =================
Adafruit_VL53L0X lox;

// ================= TIMING =================
unsigned long lastDistance = 0;
unsigned long lastFPS = 0;

// ================= FPS =================
int frameCount = 0;
float fps = 0;

// ================= LATENCY =================
volatile bool eventReady = false;
volatile unsigned long eventTime = 0;
float latency = 0;

// ================= DISTANCE =================
int distance = 0;
int prevDistance = -1;
unsigned long prevTime = 0;
float velocity = 0;

// ================= SHARED =================
volatile int shared_distance = 0;
volatile float shared_velocity = 0;
volatile float shared_latency = 0;
volatile int shared_offsetX = 0;
volatile int shared_offsetY = 0;
volatile float shared_fps = 0;

// ================= CAMERA CONFIG =================
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 21
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27

#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 19
#define Y4_GPIO_NUM 18
#define Y3_GPIO_NUM 5
#define Y2_GPIO_NUM 4
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

camera_config_t config;

void setupCamera()
{
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size = FRAMESIZE_QQVGA;
  config.fb_count = 2;
}

// ================= WEB =================
void handleRoot()
{
  String html = R"rawliteral(
  <html>
  <head>
  <script>
async function update() {
  try {
    let r = await fetch('/data');
    let d = await r.json();
    document.getElementById('dist').innerText = d.distance;
    document.getElementById('vel').innerText  = d.velocity.toFixed(3);
    document.getElementById('lat').innerText  = d.latency.toFixed(1);
    document.getElementById('fps').innerText  = d.fps;
    document.getElementById('offx').innerText = d.offsetX;
    document.getElementById('offy').innerText = d.offsetY;
  } catch(e) {
    console.error('Fetch failed:', e);
  }
}
setInterval(update, 200);
update();
</script>
  </head>
  <body>
  <h2>ESP32 Vision</h2>
  Dist:<span id="dist">0</span> mm<br>
  Vel:<span id="vel">0</span> m/s<br>
  Lat:<span id="lat">0</span> ms<br>
  FPS:<span id="fps">0</span><br>
  OffX:<span id="offx">0</span> px<br>
  OffY:<span id="offy">0</span> px<br>
  </body>
  </html>
  )rawliteral";
  server.send(200, "text/html", html);
}

void handleData()
{
  String json = "{";
  json += "\"distance\":" + String(shared_distance) + ",";
  json += "\"velocity\":" + String(shared_velocity) + ",";
  json += "\"latency\":" + String(shared_latency) + ",";
  json += "\"fps\":" + String(shared_fps) + ",";
  json += "\"offsetX\":" + String(shared_offsetX) + ",";
  json += "\"offsetY\":" + String(shared_offsetY);
  json += "}";
  server.send(200, "application/json", json);
}

// ================= STREAM =================
void handleStream()
{
  WiFiClient client = server.client();
  server.sendContent("HTTP/1.1 200 OK\r\n");
  server.sendContent("Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n");

  while (client.connected())
  {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb)
      continue;

    uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;
    bool ok = fmt2jpg(fb->buf, fb->len, fb->width, fb->height,
                      PIXFORMAT_GRAYSCALE, 80, &jpg_buf, &jpg_len);
    if (ok)
    {
      server.sendContent("--frame\r\n");
      server.sendContent("Content-Type: image/jpeg\r\n\r\n");
      client.write(jpg_buf, jpg_len);
      server.sendContent("\r\n");
      free(jpg_buf);
    }
    esp_camera_fb_return(fb);
    delay(60);
    vTaskDelay(1);
  }
}

// ================= WEB TASK =================
void vTaskWeb(void *pv)
{
  while (1)
  {
    server.handleClient();
    vTaskDelay(pdMS_TO_TICKS(2));
  }
}

// ================= SENSOR TASK =================
void vTaskSensor(void *pv)
{
  while (1)
  {
    if (millis() - lastDistance > 100)
    {
      lastDistance = millis();

      VL53L0X_RangingMeasurementData_t m;
      lox.rangingTest(&m, false);

      if (m.RangeStatus != 4)
      {
        distance = m.RangeMilliMeter - 30;
        digitalWrite(LASER_PIN, HIGH);

        if (abs(distance - prevDistance) > 5 || prevDistance == -1)
        {
          eventTime = millis();
          eventReady = true;
        }

        if (prevDistance != -1)
        {
          float dt = (millis() - prevTime) / 1000.0;
          float dx = (distance - prevDistance) / 1000.0;
          if (dt > 0)
            velocity = dx / dt;
        }

        prevTime = millis();
        prevDistance = distance;
        shared_distance = distance;
        shared_velocity = velocity;

        Serial.print("Dist:");
        Serial.print(distance);
        Serial.print(",Vel:");
        Serial.println(velocity);
      }
      else
      {
        digitalWrite(LASER_PIN, LOW);
      }
    }
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}

// ================= CAMERA TASK =================
void vTaskCamera(void *pv)
{
  while (1)
  {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb)
    {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    int w = fb->width;
    int h = fb->height;
    long sumX = 0, sumY = 0;
    int count = 0;
    int threshold = 100;

    for (int y = 0; y < h; y++)
    {
      for (int x = 0; x < w; x += 2)
      {
        int i = y * w + x;
        if (fb->buf[i] > threshold)
        {
          sumX += x;
          sumY += y;
          count++;
        }
      }
    }

    if (count > 0)
    {
      int cx = sumX / count;
      int cy = sumY / count;
      int offsetX = cx - w / 2;
      int offsetY = cy - h / 2;

      if (eventReady)
      {
        latency = millis() - eventTime;
        eventReady = false;
      }

      shared_offsetX = offsetX;
      shared_offsetY = offsetY;
      shared_latency = latency;

      Serial.print("Lat:");
      Serial.print(latency);
      Serial.print(",OffX:");
      Serial.print(offsetX);
      Serial.print(",OffY:");
      Serial.println(offsetY);
    }

    frameCount++;
    if (millis() - lastFPS >= 1000)
    {
      shared_fps = frameCount;
      frameCount = 0;
      lastFPS = millis();
    }

    esp_camera_fb_return(fb);
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}

// ================= SETUP =================
void setup()
{
  Serial.begin(115200);
  pinMode(LASER_PIN, OUTPUT);
  Wire.begin(13, 14);

  if (!lox.begin())
    while (1)
      ;

  setupCamera();
  if (esp_camera_init(&config) != ESP_OK)
    while (1)
      ;

  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED)
    delay(500);
  Serial.print("IP: ");
  Serial.println(WiFi.localIP());

  Serial.print("Subnet Mask: ");
  Serial.println(WiFi.subnetMask());

  Serial.print("Gateway: ");
  Serial.println(WiFi.gatewayIP());

  server.on("/", handleRoot);
  server.on("/data", handleData);
  server.on("/stream", handleStream);
  server.begin();

  xTaskCreatePinnedToCore(vTaskWeb, "Web", 4096, NULL, 1, NULL, 0);
  xTaskCreatePinnedToCore(vTaskSensor, "Sensor", 4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(vTaskCamera, "Camera", 8192, NULL, 2, NULL, 0);
}

// ================= LOOP =================
void loop()
{
  vTaskDelay(portMAX_DELAY);
}