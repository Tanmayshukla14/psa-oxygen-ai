/*
 * Configuration Header
 * 
 * Central configuration for the oxygen concentrator firmware.
 */

#ifndef CONFIG_H
#define CONFIG_H

// =============================================================================
// PIN DEFINITIONS
// =============================================================================

// Solenoid Valve Pins
#define PIN_VALVE_INLET_A       12  // Inlet valve for Bed A
#define PIN_VALVE_INLET_B       13  // Inlet valve for Bed B
#define PIN_VALVE_EXHAUST_A     14  // Exhaust valve for Bed A
#define PIN_VALVE_EXHAUST_B     27  // Exhaust valve for Bed B
#define PIN_VALVE_EQUALIZATION  26  // Equalization valve between beds

// Sensor Pins
#define PIN_PRESSURE_1          36  // ADC pin for pressure transducer 1 (Bed A)
#define PIN_PRESSURE_2          39  // ADC pin for pressure transducer 2 (Bed B)
#define PIN_O2_SENSOR_TX        17  // UART TX for ultrasonic O2 sensor
#define PIN_O2_SENSOR_RX        16  // UART RX for ultrasonic O2 sensor
#define PIN_DHT22               21  // DHT22 temperature/humidity sensor

// Control Pins
#define PIN_MANUAL_OVERRIDE     4   // Manual override button (interrupt)
#define PIN_STATUS_LED          2   // Status LED

// SD Card Pins (VSPI)
#define PIN_SD_CS               5
#define PIN_SD_MOSI             23
#define PIN_SD_MISO             19
#define PIN_SD_CLK              18

// =============================================================================
// TIMING PARAMETERS
// =============================================================================

// Golden Cycle (Standard Mode) - Fixed timing
#define GOLDEN_CYCLE_T_ADS      7.0f    // Adsorption time (seconds)
#define GOLDEN_CYCLE_T_EQ       1.0f    // Equalization time (seconds)

// Timing limits for AI mode
#define MIN_T_ADS               3.0f    // Minimum adsorption time
#define MAX_T_ADS               15.0f   // Maximum adsorption time
#define MIN_T_EQ                0.5f    // Minimum equalization time
#define MAX_T_EQ                3.0f    // Maximum equalization time

// Valve actuation delay (milliseconds)
#define VALVE_SWITCH_DELAY_MS   50

// =============================================================================
// SAFETY THRESHOLDS
// =============================================================================

// Watchdog timeout
#define WATCHDOG_TIMEOUT_S      5       // Watchdog timeout in seconds

// O2 purity thresholds
#define O2_LOW_THRESHOLD        0.85f   // Below this triggers Standard Mode fallback
#define O2_CRITICAL_THRESHOLD   0.70f   // Below this triggers safe shutdown

// Pressure limits (kPa)
#define PRESSURE_MIN            30.0f   // Minimum valid pressure
#define PRESSURE_MAX            350.0f  // Maximum allowed pressure
#define PRESSURE_CRITICAL       400.0f  // Critical overpressure

// Sensor timeout (milliseconds)
#define SENSOR_TIMEOUT_MS       2000    // Time before sensor is considered failed

// =============================================================================
// AI MODEL PARAMETERS
// =============================================================================

// Model input normalization
#define INPUT_P1_MIN            50.0f
#define INPUT_P1_MAX            300.0f
#define INPUT_P2_MIN            50.0f
#define INPUT_P2_MAX            300.0f
#define INPUT_O2_MIN            0.21f
#define INPUT_O2_MAX            0.95f
#define INPUT_HUMIDITY_MIN      0.0f
#define INPUT_HUMIDITY_MAX      1.0f
#define INPUT_DP_MIN            -50.0f
#define INPUT_DP_MAX            50.0f

// Model output scaling
#define OUTPUT_T_ADS_SCALE      3.0f    // Maps [-1,1] to +/-3 seconds
#define OUTPUT_T_EQ_SCALE       1.0f    // Maps [-1,1] to +/-1 second

// =============================================================================
// DATA LOGGING
// =============================================================================

// Log file settings
#define LOG_FILENAME_PREFIX     "/psa_log"
#define LOG_FILE_EXTENSION      ".csv"
#define LOG_INTERVAL_MS         100     // Log every 100ms
#define LOG_BUFFER_SIZE         512     // Buffer size in bytes
#define LOG_FLUSH_INTERVAL_MS   5000    // Flush to SD every 5 seconds

// =============================================================================
// SENSOR CALIBRATION
// =============================================================================

// Pressure sensor calibration (ADC to kPa)
// Assumes 0-3.3V -> 0-500 kPa linear sensor
#define PRESSURE_ADC_RESOLUTION 4095.0f
#define PRESSURE_SENSOR_MAX_KPA 500.0f
#define PRESSURE_OFFSET_KPA     0.0f

// DHT22 calibration
#define HUMIDITY_OFFSET         0.0f
#define TEMPERATURE_OFFSET      0.0f

// =============================================================================
// DEBUG OPTIONS
// =============================================================================

#define DEBUG_PRINT_INTERVAL_MS 1000    // Debug print interval
#define ENABLE_SERIAL_DEBUG     1       // Enable serial debug output
#define ENABLE_DETAILED_LOG     0       // Enable detailed logging (high memory)

#endif // CONFIG_H
