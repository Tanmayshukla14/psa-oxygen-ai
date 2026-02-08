/*
 * ESP32-S3 Oxygen Concentrator Firmware
 * 
 * Dual-layer architecture:
 * - Layer 1 (AI Mode): TensorFlow Lite Micro inference for adaptive PSA timing
 * - Layer 2 (Standard Mode): Fixed "Golden Cycle" timing with manual override
 * 
 * Safety features:
 * - Watchdog timer (5s timeout)
 * - Sensor validation with timeout detection
 * - Automatic fallback to Standard Mode if O2% < 85%
 */

#include <Arduino.h>
#include "config.h"
#include "valve_controller.h"
#include "ai_controller.h"
#include "standard_controller.h"
#include "safety_monitor.h"
#include "sensors.h"
#include "data_logger.h"
#include <esp_task_wdt.h>

// Global controllers
ValveController valveController;
AIController aiController;
StandardController standardController;
SafetyMonitor safetyMonitor;
SensorHub sensorHub;
DataLogger dataLogger;

// Operating mode
volatile bool aiModeEnabled = true;
volatile bool manualOverrideActive = false;

// Interrupt pin for manual override
const int MANUAL_OVERRIDE_PIN = 4;

// Timing
unsigned long lastCycleTime = 0;
unsigned long cycleCount = 0;

/**
 * Interrupt handler for manual override button
 */
void IRAM_ATTR onManualOverride() {
    manualOverrideActive = true;
    aiModeEnabled = false;
}

/**
 * Initialize all subsystems
 */
void setup() {
    // Initialize serial for debugging
    Serial.begin(115200);
    delay(1000);
    
    Serial.println("===========================================");
    Serial.println("ESP32-S3 Oxygen Concentrator Firmware");
    Serial.println("Version: 1.0.0");
    Serial.println("===========================================\n");
    
    // Initialize watchdog timer (5 second timeout)
    Serial.println("Initializing watchdog timer...");
    esp_task_wdt_init(WATCHDOG_TIMEOUT_S, true);
    esp_task_wdt_add(NULL);
    
    // Initialize sensors
    Serial.println("Initializing sensors...");
    if (!sensorHub.begin()) {
        Serial.println("ERROR: Sensor initialization failed!");
        // Fall back to standard mode on sensor failure
        aiModeEnabled = false;
    }
    
    // Initialize valve controller
    Serial.println("Initializing valve controller...");
    valveController.begin();
    
    // Initialize AI controller
    Serial.println("Initializing AI controller...");
    if (!aiController.begin()) {
        Serial.println("WARNING: AI model load failed, using Standard Mode");
        aiModeEnabled = false;
    }
    
    // Initialize standard controller
    Serial.println("Initializing standard controller...");
    standardController.begin();
    
    // Initialize safety monitor
    Serial.println("Initializing safety monitor...");
    safetyMonitor.begin(&sensorHub, &valveController);
    
    // Initialize data logger
    Serial.println("Initializing data logger...");
    if (!dataLogger.begin()) {
        Serial.println("WARNING: SD card not found, logging disabled");
    }
    
    // Setup manual override interrupt
    pinMode(MANUAL_OVERRIDE_PIN, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(MANUAL_OVERRIDE_PIN), 
                    onManualOverride, FALLING);
    
    Serial.println("\nInitialization complete!");
    Serial.println(aiModeEnabled ? "Starting in AI Mode" : "Starting in Standard Mode");
    Serial.println("-------------------------------------------\n");
    
    lastCycleTime = millis();
}

/**
 * Main control loop
 */
void loop() {
    // Reset watchdog timer
    esp_task_wdt_reset();
    
    // Read all sensors
    SensorData sensors = sensorHub.read();
    
    // Run safety checks
    SafetyStatus safety = safetyMonitor.check(sensors);
    
    // Handle safety conditions
    if (safety.criticalFault) {
        Serial.println("CRITICAL FAULT: Initiating safe shutdown");
        valveController.safeShutdown();
        while (true) {
            esp_task_wdt_reset();
            delay(1000);
            Serial.println("System halted - critical fault");
        }
    }
    
    // Check for AI mode fallback condition
    if (aiModeEnabled && safety.lowOxygenWarning) {
        Serial.println("WARNING: O2 below threshold, switching to Standard Mode");
        aiModeEnabled = false;
    }
    
    // Check for manual override
    if (manualOverrideActive) {
        Serial.println("Manual override activated - Standard Mode");
        // Manual override stays active until system reset
    }
    
    // Run appropriate controller
    PSAState currentState;
    float t_ads, t_eq;
    
    if (aiModeEnabled && !safety.sensorFault) {
        // AI Mode: Use TensorFlow Lite inference
        AIOutput aiOutput = aiController.infer(sensors);
        t_ads = aiOutput.t_ads;
        t_eq = aiOutput.t_eq;
        currentState = valveController.runCycle(t_ads, t_eq);
    } else {
        // Standard Mode: Use fixed Golden Cycle
        currentState = standardController.runCycle(&valveController);
        t_ads = GOLDEN_CYCLE_T_ADS;
        t_eq = GOLDEN_CYCLE_T_EQ;
    }
    
    // Log data
    dataLogger.log(
        sensors,
        t_ads,
        t_eq,
        currentState,
        aiModeEnabled ? 1 : 0
    );
    
    // Print status periodically
    static unsigned long lastPrint = 0;
    if (millis() - lastPrint > 1000) {
        printStatus(sensors, currentState, t_ads, t_eq);
        lastPrint = millis();
    }
    
    // Update cycle counter
    if (currentState == PSAState::ADSORPTION_BED_A && 
        valveController.isPhaseStart()) {
        cycleCount++;
    }
    
    // Small delay to prevent tight loop
    delay(10);
}

/**
 * Print current status to serial
 */
void printStatus(const SensorData& sensors, PSAState state, 
                 float t_ads, float t_eq) {
    const char* stateNames[] = {
        "ADS_A", "EQ_AB", "ADS_B", "EQ_BA"
    };
    
    Serial.printf("Cycle %lu | State: %s | Mode: %s\n",
                  cycleCount, stateNames[(int)state],
                  aiModeEnabled ? "AI" : "STD");
    Serial.printf("  P1: %.1f kPa | P2: %.1f kPa\n",
                  sensors.pressure1, sensors.pressure2);
    Serial.printf("  O2: %.1f%% | Humidity: %.1f%%\n",
                  sensors.o2Purity * 100, sensors.humidity);
    Serial.printf("  T_ads: %.1fs | T_eq: %.1fs\n",
                  t_ads, t_eq);
    Serial.println();
}
