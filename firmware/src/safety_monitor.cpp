/*
 * Safety Monitor Implementation
 * 
 * Safety monitoring and automatic fallback system.
 */

#include "safety_monitor.h"

void SafetyMonitor::begin(SensorHub* sensors, ValveController* valves) {
    sensorHub = sensors;
    valveController = valves;
    enabled = true;
    
    // Reset counters
    lowO2Count = 0;
    sensorFaultCount = 0;
    overpressureCount = 0;
    
    lastCheckTime = millis();
    
    // Initialize status
    lastStatus = {};
    lastStatus.systemOk = true;
    lastStatus.faultDescription = "System OK";
    
    Serial.println("Safety monitor initialized");
    Serial.printf("  O2 low threshold: %.1f%%\n", O2_LOW_THRESHOLD * 100);
    Serial.printf("  O2 critical threshold: %.1f%%\n", O2_CRITICAL_THRESHOLD * 100);
    Serial.printf("  Pressure limits: %.1f - %.1f kPa\n", PRESSURE_MIN, PRESSURE_MAX);
}

SafetyStatus SafetyMonitor::check(const SensorData& sensors) {
    SafetyStatus status = {};
    status.systemOk = true;
    status.faultDescription = "";
    
    if (!enabled) {
        lastStatus = status;
        return status;
    }
    
    // Perform all safety checks
    checkO2Level(sensors, status);
    checkPressure(sensors, status);
    checkSensors(sensors, status);
    
    // Determine overall status
    if (status.criticalFault) {
        status.systemOk = false;
        emergencyShutdown(status.faultDescription);
    } else if (status.lowOxygenWarning || status.sensorFault || status.pressureWarning) {
        status.systemOk = false;
    }
    
    lastStatus = status;
    lastCheckTime = millis();
    
    return status;
}

bool SafetyMonitor::checkO2Level(const SensorData& sensors, SafetyStatus& status) {
    // Only check if sensor is valid
    if (!sensors.o2Valid) {
        return true;  // Can't check, assume OK
    }
    
    float o2 = sensors.o2Purity;
    
    // Check for critical O2 level
    if (o2 < O2_CRITICAL_THRESHOLD) {
        lowO2Count++;
        
        if (lowO2Count >= FAULT_CONFIRM_COUNT) {
            status.criticalFault = true;
            status.faultDescription = "CRITICAL: O2 below " + 
                String(O2_CRITICAL_THRESHOLD * 100, 0) + "%";
            return false;
        }
    }
    // Check for low O2 warning
    else if (o2 < O2_LOW_THRESHOLD) {
        lowO2Count++;
        
        if (lowO2Count >= FAULT_CONFIRM_COUNT) {
            status.lowOxygenWarning = true;
            if (status.faultDescription.length() > 0) {
                status.faultDescription += "; ";
            }
            status.faultDescription += "Low O2: " + String(o2 * 100, 1) + "%";
        }
    } else {
        // O2 is OK, reset counter
        lowO2Count = 0;
    }
    
    return !status.lowOxygenWarning && !status.criticalFault;
}

bool SafetyMonitor::checkPressure(const SensorData& sensors, SafetyStatus& status) {
    float p1 = sensors.pressure1;
    float p2 = sensors.pressure2;
    
    // Check for critical overpressure
    if (p1 > PRESSURE_CRITICAL || p2 > PRESSURE_CRITICAL) {
        overpressureCount++;
        
        if (overpressureCount >= 2) {  // Less debouncing for critical
            status.criticalFault = true;
            status.overpressure = true;
            status.faultDescription = "CRITICAL: Overpressure detected (" +
                String(max(p1, p2), 1) + " kPa)";
            return false;
        }
    }
    // Check for pressure warning
    else if (p1 > PRESSURE_MAX || p2 > PRESSURE_MAX) {
        overpressureCount++;
        
        if (overpressureCount >= FAULT_CONFIRM_COUNT) {
            status.pressureWarning = true;
            if (status.faultDescription.length() > 0) {
                status.faultDescription += "; ";
            }
            status.faultDescription += "High pressure warning";
        }
    }
    // Check for unusually low pressure (possible leak)
    else if ((p1 < PRESSURE_MIN && sensors.pressure1Valid) || 
             (p2 < PRESSURE_MIN && sensors.pressure2Valid)) {
        status.pressureWarning = true;
        if (status.faultDescription.length() > 0) {
            status.faultDescription += "; ";
        }
        status.faultDescription += "Low pressure warning (possible leak)";
    } else {
        overpressureCount = 0;
    }
    
    return !status.pressureWarning && !status.overpressure;
}

bool SafetyMonitor::checkSensors(const SensorData& sensors, SafetyStatus& status) {
    bool allValid = sensors.pressure1Valid && 
                    sensors.pressure2Valid && 
                    sensors.o2Valid;
    
    if (!allValid) {
        sensorFaultCount++;
        
        if (sensorFaultCount >= FAULT_CONFIRM_COUNT) {
            status.sensorFault = true;
            
            String faultDetails = "Sensor fault:";
            if (!sensors.pressure1Valid) faultDetails += " P1";
            if (!sensors.pressure2Valid) faultDetails += " P2";
            if (!sensors.o2Valid) faultDetails += " O2";
            
            if (status.faultDescription.length() > 0) {
                status.faultDescription += "; ";
            }
            status.faultDescription += faultDetails;
        }
    } else {
        sensorFaultCount = 0;
    }
    
    // Humidity sensor is not critical
    // (just log if invalid)
    if (!sensors.humidityValid && sensorFaultCount == 0) {
        Serial.println("Warning: Humidity sensor invalid (non-critical)");
    }
    
    return !status.sensorFault;
}

void SafetyMonitor::emergencyShutdown(const String& reason) {
    Serial.println("\n!!! EMERGENCY SHUTDOWN !!!");
    Serial.println("Reason: " + reason);
    Serial.println("Closing all valves...\n");
    
    // Command valve controller to safe shutdown
    if (valveController != nullptr) {
        valveController->safeShutdown();
    }
}

void SafetyMonitor::resetFaults() {
    lowO2Count = 0;
    sensorFaultCount = 0;
    overpressureCount = 0;
    
    lastStatus = {};
    lastStatus.systemOk = true;
    lastStatus.faultDescription = "Faults reset";
    
    Serial.println("Safety faults reset");
}
