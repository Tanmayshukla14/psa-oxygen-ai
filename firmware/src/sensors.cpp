/*
 * Sensor Hub Implementation
 * 
 * Interfaces for all sensors: pressure transducers, O2 sensor, DHT22.
 */

#include "sensors.h"
#include <DHT.h>

// DHT sensor instance
static DHT dht(PIN_DHT22, DHT22);

// Serial port for O2 sensor (using Serial2)
#define O2_SERIAL Serial2

bool SensorHub::begin() {
    Serial.println("Initializing sensors...");
    
    // Initialize ADC for pressure sensors
    analogReadResolution(12);  // 12-bit ADC (0-4095)
    analogSetAttenuation(ADC_11db);  // Full range 0-3.3V
    
    // Initialize DHT22
    dht.begin();
    
    // Initialize O2 sensor serial
    O2_SERIAL.begin(9600, SERIAL_8N1, PIN_O2_SENSOR_RX, PIN_O2_SENSOR_TX);
    
    // Initialize history arrays
    historyIndex = 0;
    for (int i = 0; i < PRESSURE_HISTORY_SIZE; i++) {
        p1History[i] = 101.325;  // Ambient pressure
        p2History[i] = 101.325;
        timeHistory[i] = 0;
    }
    
    // Initialize calibration offsets
    pressureOffset1 = PRESSURE_OFFSET_KPA;
    pressureOffset2 = PRESSURE_OFFSET_KPA;
    
    // Initialize timing
    lastValidO2Time = millis();
    lastValidPressureTime = millis();
    lastValidDHTTime = millis();
    lastDHTRead = 0;
    
    // Initialize last reading
    lastReading = {};
    lastReading.pressure1 = 101.325;
    lastReading.pressure2 = 101.325;
    lastReading.o2Purity = 0.21;
    lastReading.humidity = 50.0;
    lastReading.temperature = 25.0;
    lastReading.pressure1Valid = true;
    lastReading.pressure2Valid = true;
    lastReading.o2Valid = true;
    lastReading.humidityValid = true;
    
    // Wait for sensors to stabilize
    delay(500);
    
    // Do initial readings
    read();
    
    Serial.println("Sensors initialized");
    return true;
}

SensorData SensorHub::read() {
    SensorData data;
    data.timestamp = millis();
    
    // Read pressure sensors
    float p1Raw = readPressure(PIN_PRESSURE_1, pressureOffset1);
    float p2Raw = readPressure(PIN_PRESSURE_2, pressureOffset2);
    
    // Validate pressure readings
    data.pressure1Valid = (p1Raw >= PRESSURE_MIN && p1Raw <= PRESSURE_MAX);
    data.pressure2Valid = (p2Raw >= PRESSURE_MIN && p2Raw <= PRESSURE_MAX);
    
    if (data.pressure1Valid) {
        data.pressure1 = applyEMA(p1Raw, lastReading.pressure1, 0.3);
        lastValidPressureTime = data.timestamp;
    } else {
        data.pressure1 = lastReading.pressure1;  // Use last valid reading
    }
    
    if (data.pressure2Valid) {
        data.pressure2 = applyEMA(p2Raw, lastReading.pressure2, 0.3);
    } else {
        data.pressure2 = lastReading.pressure2;
    }
    
    // Update pressure history
    p1History[historyIndex] = data.pressure1;
    p2History[historyIndex] = data.pressure2;
    timeHistory[historyIndex] = data.timestamp;
    historyIndex = (historyIndex + 1) % PRESSURE_HISTORY_SIZE;
    
    // Calculate pressure derivatives
    data.dp1_dt = calculateDerivative(p1History);
    data.dp2_dt = calculateDerivative(p2History);
    
    // Read O2 sensor
    float o2Raw = readO2Sensor();
    
    if (o2Raw >= 0.0 && o2Raw <= 1.0) {
        data.o2Purity = applyEMA(o2Raw, lastReading.o2Purity, 0.2);
        data.o2Valid = true;
        lastValidO2Time = data.timestamp;
    } else {
        data.o2Purity = lastReading.o2Purity;
        data.o2Valid = (data.timestamp - lastValidO2Time) < SENSOR_TIMEOUT_MS;
    }
    
    // Read DHT22 (less frequent - every 2 seconds)
    if (data.timestamp - lastDHTRead > 2000) {
        float temp, hum;
        if (readDHT(temp, hum)) {
            data.temperature = temp + TEMPERATURE_OFFSET;
            data.humidity = hum + HUMIDITY_OFFSET;
            data.humidityValid = true;
            lastValidDHTTime = data.timestamp;
            lastTemperature = data.temperature;
            lastHumidity = data.humidity;
        } else {
            data.temperature = lastTemperature;
            data.humidity = lastHumidity;
            data.humidityValid = (data.timestamp - lastValidDHTTime) < SENSOR_TIMEOUT_MS;
        }
        lastDHTRead = data.timestamp;
    } else {
        data.temperature = lastTemperature;
        data.humidity = lastHumidity;
        data.humidityValid = lastReading.humidityValid;
    }
    
    // Derive flow rate from pressure differential
    // Simplified flow estimation based on pressure ratio
    float pressureRatio = max(data.pressure1, data.pressure2) / 101.325;
    data.flowRate = constrain(2.0 * (pressureRatio - 1.0), 0.0, 5.0);
    
    // Store as last reading
    lastReading = data;
    
    return data;
}

float SensorHub::readPressure(int pin, float offset) {
    // Read ADC multiple times and average
    const int numSamples = 10;
    long adcSum = 0;
    
    for (int i = 0; i < numSamples; i++) {
        adcSum += analogRead(pin);
        delayMicroseconds(100);
    }
    
    float adcAvg = adcSum / (float)numSamples;
    
    // Convert ADC to pressure
    // Assumes linear 0-3.3V -> 0-500 kPa sensor
    float voltage = (adcAvg / PRESSURE_ADC_RESOLUTION) * 3.3;
    float pressure = (voltage / 3.3) * PRESSURE_SENSOR_MAX_KPA + offset;
    
    return pressure;
}

float SensorHub::readO2Sensor() {
    /*
     * Ultrasonic O2 sensor communication
     * 
     * Many ultrasonic O2 sensors use a simple ASCII protocol:
     * - Send query command
     * - Receive response with O2 percentage
     * 
     * This implementation is generic - adjust for specific sensor.
     */
    
    // Clear input buffer
    while (O2_SERIAL.available()) {
        O2_SERIAL.read();
    }
    
    // Send query (adjust command for your sensor)
    O2_SERIAL.print("R\r\n");
    
    // Wait for response (with timeout)
    unsigned long startTime = millis();
    String response = "";
    
    while (millis() - startTime < 200) {  // 200ms timeout
        if (O2_SERIAL.available()) {
            char c = O2_SERIAL.read();
            if (c == '\n' || c == '\r') {
                if (response.length() > 0) {
                    break;
                }
            } else {
                response += c;
            }
        }
    }
    
    // Parse response
    // Expected format: "O2: XX.X" or just "XX.X"
    float o2Percent = -1;
    
    if (response.length() > 0) {
        // Try to find numeric value
        int startIdx = 0;
        for (int i = 0; i < response.length(); i++) {
            if (isdigit(response[i]) || response[i] == '.') {
                startIdx = i;
                break;
            }
        }
        
        o2Percent = response.substring(startIdx).toFloat();
    }
    
    // Convert percentage to fraction
    if (o2Percent >= 0 && o2Percent <= 100) {
        return o2Percent / 100.0;
    }
    
    // If no valid reading, return -1 to indicate error
    return -1;
}

bool SensorHub::readDHT(float& temperature, float& humidity) {
    humidity = dht.readHumidity();
    temperature = dht.readTemperature();
    
    // Check if reads failed
    if (isnan(humidity) || isnan(temperature)) {
        return false;
    }
    
    return true;
}

float SensorHub::calculateDerivative(const float* history) {
    /*
     * Calculate derivative using linear regression over history window
     */
    
    // Need at least 2 points
    int validPoints = 0;
    float sumT = 0, sumP = 0, sumTP = 0, sumT2 = 0;
    
    unsigned long currentTime = timeHistory[(historyIndex + PRESSURE_HISTORY_SIZE - 1) % PRESSURE_HISTORY_SIZE];
    
    for (int i = 0; i < PRESSURE_HISTORY_SIZE; i++) {
        if (timeHistory[i] > 0) {
            float t = (timeHistory[i] - currentTime) / 1000.0;  // Time in seconds (negative)
            float p = history[i];
            
            sumT += t;
            sumP += p;
            sumTP += t * p;
            sumT2 += t * t;
            validPoints++;
        }
    }
    
    if (validPoints < 2) {
        return 0;
    }
    
    // Linear regression slope
    float denominator = validPoints * sumT2 - sumT * sumT;
    if (abs(denominator) < 0.0001) {
        return 0;
    }
    
    float slope = (validPoints * sumTP - sumT * sumP) / denominator;
    return slope;  // kPa/s
}

float SensorHub::applyEMA(float newValue, float oldValue, float alpha) {
    return alpha * newValue + (1 - alpha) * oldValue;
}

bool SensorHub::isHealthy() const {
    unsigned long now = millis();
    
    // Check if all sensors have valid recent readings
    bool pressureHealthy = (now - lastValidPressureTime) < SENSOR_TIMEOUT_MS;
    bool o2Healthy = (now - lastValidO2Time) < SENSOR_TIMEOUT_MS;
    bool dhtHealthy = (now - lastValidDHTTime) < SENSOR_TIMEOUT_MS * 2;  // DHT more lenient
    
    return pressureHealthy && o2Healthy;  // DHT not critical
}

void SensorHub::calibratePressureSensors() {
    Serial.println("Calibrating pressure sensors (ensure system at ambient pressure)...");
    
    // Read current pressure values
    float p1 = readPressure(PIN_PRESSURE_1, 0);
    float p2 = readPressure(PIN_PRESSURE_2, 0);
    
    // Calculate offsets to make current reading equal to ambient
    pressureOffset1 = 101.325 - p1;
    pressureOffset2 = 101.325 - p2;
    
    Serial.printf("Pressure sensor 1 offset: %.2f kPa\n", pressureOffset1);
    Serial.printf("Pressure sensor 2 offset: %.2f kPa\n", pressureOffset2);
    Serial.println("Calibration complete");
}
