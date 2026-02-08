/*
 * Sensor Hub Header
 * 
 * Interface for all sensors in the oxygen concentrator system.
 */

#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include "config.h"

/**
 * Sensor data structure containing all sensor readings
 */
struct SensorData {
    float pressure1;      // Bed A pressure (kPa)
    float pressure2;      // Bed B pressure (kPa)
    float o2Purity;       // O2 concentration (0.0 - 1.0)
    float flowRate;       // Flow rate (LPM) - derived
    float humidity;       // Relative humidity (0 - 100%)
    float temperature;    // Temperature (°C)
    
    // Pressure derivatives for breakthrough detection
    float dp1_dt;         // Rate of change of P1 (kPa/s)
    float dp2_dt;         // Rate of change of P2 (kPa/s)
    
    // Validity flags
    bool pressure1Valid;
    bool pressure2Valid;
    bool o2Valid;
    bool humidityValid;
    
    // Timestamp
    unsigned long timestamp;
};

/**
 * Sensor Hub Class
 * 
 * Manages all sensor interfaces and provides unified data access.
 */
class SensorHub {
public:
    /**
     * Initialize all sensors
     * @return true if at least critical sensors initialized
     */
    bool begin();
    
    /**
     * Read all sensors and return data structure
     * @return SensorData with current readings
     */
    SensorData read();
    
    /**
     * Get the last valid sensor reading
     */
    const SensorData& getLastReading() const { return lastReading; }
    
    /**
     * Check if sensors are healthy
     */
    bool isHealthy() const;
    
    /**
     * Calibrate pressure sensors (zero offset)
     */
    void calibratePressureSensors();
    
private:
    // Last valid readings
    SensorData lastReading;
    
    // Pressure history for derivative calculation
    static const int PRESSURE_HISTORY_SIZE = 10;
    float p1History[PRESSURE_HISTORY_SIZE];
    float p2History[PRESSURE_HISTORY_SIZE];
    unsigned long timeHistory[PRESSURE_HISTORY_SIZE];
    int historyIndex;
    
    // Calibration offsets
    float pressureOffset1;
    float pressureOffset2;
    
    // Sensor health tracking
    unsigned long lastValidO2Time;
    unsigned long lastValidPressureTime;
    unsigned long lastValidDHTTime;
    
    // DHT sensor data
    float lastTemperature;
    float lastHumidity;
    unsigned long lastDHTRead;
    
    /**
     * Read pressure transducer
     * @param pin ADC pin
     * @param offset Calibration offset
     * @return Pressure in kPa
     */
    float readPressure(int pin, float offset);
    
    /**
     * Read ultrasonic O2 sensor
     * @return O2 concentration (0.0 - 1.0)
     */
    float readO2Sensor();
    
    /**
     * Read DHT22 sensor
     * @param temperature Output temperature
     * @param humidity Output humidity
     * @return true if read successful
     */
    bool readDHT(float& temperature, float& humidity);
    
    /**
     * Calculate pressure derivative
     * @param history Pressure history array
     * @return Rate of change (kPa/s)
     */
    float calculateDerivative(const float* history);
    
    /**
     * Apply exponential moving average filter
     */
    float applyEMA(float newValue, float oldValue, float alpha);
};

#endif // SENSORS_H
