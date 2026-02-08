/*
 * Safety Monitor Header
 * 
 * Safety monitoring and automatic fallback system.
 */

#ifndef SAFETY_MONITOR_H
#define SAFETY_MONITOR_H

#include <Arduino.h>
#include "config.h"
#include "sensors.h"
#include "valve_controller.h"

/**
 * Safety status structure
 */
struct SafetyStatus {
    bool systemOk;           // Overall system status
    bool lowOxygenWarning;   // O2% below threshold
    bool criticalFault;      // Requires immediate shutdown
    bool sensorFault;        // One or more sensors failed
    bool pressureWarning;    // Pressure outside normal range
    bool overpressure;       // Critical overpressure
    
    // Fault details
    String faultDescription;
};

/**
 * Safety Monitor Class
 * 
 * Monitors system health and triggers safety actions.
 */
class SafetyMonitor {
public:
    /**
     * Initialize the safety monitor
     */
    void begin(SensorHub* sensors, ValveController* valves);
    
    /**
     * Check all safety conditions
     * @param sensors Current sensor readings
     * @return SafetyStatus with current safety state
     */
    SafetyStatus check(const SensorData& sensors);
    
    /**
     * Get the last safety status
     */
    const SafetyStatus& getLastStatus() const { return lastStatus; }
    
    /**
     * Reset fault counters (after manual override)
     */
    void resetFaults();
    
    /**
     * Enable/disable safety checks (for testing only)
     */
    void setEnabled(bool enable) { enabled = enable; }
    
private:
    SensorHub* sensorHub;
    ValveController* valveController;
    
    SafetyStatus lastStatus;
    bool enabled;
    
    // Fault counters (for debouncing)
    int lowO2Count;
    int sensorFaultCount;
    int overpressureCount;
    
    // Thresholds for fault confirmation
    static const int FAULT_CONFIRM_COUNT = 5;
    
    // Last check time
    unsigned long lastCheckTime;
    
    /**
     * Check O2 purity levels
     */
    bool checkO2Level(const SensorData& sensors, SafetyStatus& status);
    
    /**
     * Check pressure levels
     */
    bool checkPressure(const SensorData& sensors, SafetyStatus& status);
    
    /**
     * Check sensor validity
     */
    bool checkSensors(const SensorData& sensors, SafetyStatus& status);
    
    /**
     * Trigger emergency shutdown
     */
    void emergencyShutdown(const String& reason);
};

#endif // SAFETY_MONITOR_H
