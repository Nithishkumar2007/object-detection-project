/*
  ESP32 Object-Name Indicator Node (Serial-controlled)
  -------------------------------------------------------
  Companion sketch for object_detector.py running on a laptop.
  The laptop does object identification (OpenCV DNN + MobileNet-SSD)
  and sends the DETECTED OBJECT'S NAME as a text line over serial,
  e.g. "person\n", "bottle\n", "chair\n", or "none\n" when the area
  is clear.

  This sketch:
    - Prints the object name to the Serial Monitor (visible on your
      laptop even without a physical screen on the ESP32)
    - Turns the LED/buzzer ON whenever ANY object is detected
    - Blinks the LED a specific number of times based on the object
      type, as a simple non-display way to "announce" what it saw
      (useful if you don't have an OLED/LCD attached)
*/

#define LED_PIN     2
#define BUZZER_PIN 15

String currentObject = "none";

// Assign a distinct number of short blinks to a few common classes.
// Anything not listed just blinks once as a generic "object detected".
int blinkCountForObject(const String &name) {
  if (name == "person")   return 1;
  if (name == "bottle")   return 2;
  if (name == "chair")    return 3;
  if (name == "cell phone") return 4;
  if (name == "dog")      return 5;
  if (name == "car")      return 6;
  return 1; // default for any other recognized object
}

void blinkPattern(int times) {
  for (int i = 0; i < times; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(150);
    digitalWrite(LED_PIN, LOW);
    delay(150);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);
  Serial.println("ESP32 Object Indicator Node ready. Waiting for object names...");
}

void loop() {
  if (Serial.available() > 0) {
    String received = Serial.readStringUntil('\n');
    received.trim();

    if (received.length() == 0) return;

    if (received == "none") {
      currentObject = "none";
      digitalWrite(LED_PIN, LOW);
      digitalWrite(BUZZER_PIN, LOW);
      Serial.println("Status: Area clear");
    } else {
      currentObject = received;
      digitalWrite(BUZZER_PIN, HIGH);
      Serial.print("Object detected: ");
      Serial.println(currentObject);

      int blinks = blinkCountForObject(currentObject);
      blinkPattern(blinks);

      digitalWrite(BUZZER_PIN, LOW); // brief buzz, then off
    }
  }
}
