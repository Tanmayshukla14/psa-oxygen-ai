/*
 * Data Logger Header
 * 
 * SD card logging for PSA cycle data.
 */

#ifndef DATA_LOGGER_H
#define DATA_LOGGER_H

#include <Arduino.h>
#include <SD.h>
#include "config.h"
#include "sensors.h"
#include "valve_controller.h"

/**
 * Data Logger Class
 * 
 * Logs PSA cycle data to SD card in CSV format for analysis.
 * 
 * CSV Format:
 * timestamp,p1,p2,o2_purity,humidity,t_ads,t_eq,state,mode
 */
class DataLogger {
public:
    /**
     * Initialize the data logger
     * @return true if SD card initialized successfully
     */
    bool begin();
    
    /**
     * Log a data point
     */
    void log(const SensorData& sensors, 
             float t_ads, 
             float t_eq,
             PSAState state,
             int mode);
    
    /**
     * Force flush buffer to SD card
     */
    void flush();
    
    /**
     * Close current log file
     */
    void close();
    
    /**
     * Check if logging is enabled
     */
    bool isEnabled() const { return sdInitialized; }
    
    /**
     * Get current log file name
     */
    String getCurrentLogFile() const { return currentLogFile; }
    
    /**
     * Get total bytes written
     */
    unsigned long getBytesWritten() const { return bytesWritten; }
    
private:
    bool sdInitialized;
    File logFile;
    String currentLogFile;
    
    // Buffer for batching writes
    char buffer[LOG_BUFFER_SIZE];
    size_t bufferPos;
    
    // Statistics
    unsigned long bytesWritten;
    unsigned long lastFlushTime;
    unsigned long logCount;
    unsigned long lastLogTime;
    
    /**
     * Create a new log file with timestamp name
     */
    bool createNewLogFile();
    
    /**
     * Write buffer to file
     */
    void writeBuffer();
    
    /**
     * Append data to buffer
     */
    void appendToBuffer(const char* data);
};

#endif // DATA_LOGGER_H
