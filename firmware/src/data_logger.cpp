/*
 * Data Logger Implementation
 * 
 * SD card logging for PSA cycle data.
 */

#include "data_logger.h"
#include <SPI.h>

bool DataLogger::begin() {
    sdInitialized = false;
    bufferPos = 0;
    bytesWritten = 0;
    lastFlushTime = 0;
    logCount = 0;
    lastLogTime = 0;
    
    Serial.println("Initializing SD card...");
    
    // Initialize SPI for SD card
    SPI.begin(PIN_SD_CLK, PIN_SD_MISO, PIN_SD_MOSI, PIN_SD_CS);
    
    // Initialize SD card
    if (!SD.begin(PIN_SD_CS)) {
        Serial.println("SD card initialization failed");
        return false;
    }
    
    // Check card type
    uint8_t cardType = SD.cardType();
    if (cardType == CARD_NONE) {
        Serial.println("No SD card inserted");
        return false;
    }
    
    Serial.printf("SD Card Type: ");
    switch (cardType) {
        case CARD_MMC:  Serial.println("MMC"); break;
        case CARD_SD:   Serial.println("SDSC"); break;
        case CARD_SDHC: Serial.println("SDHC"); break;
        default:        Serial.println("Unknown"); break;
    }
    
    // Print card size
    uint64_t cardSize = SD.cardSize() / (1024 * 1024);
    Serial.printf("SD Card Size: %lluMB\n", cardSize);
    
    // Create data directory if it doesn't exist
    if (!SD.exists("/data")) {
        SD.mkdir("/data");
    }
    
    // Create new log file
    if (!createNewLogFile()) {
        Serial.println("Failed to create log file");
        return false;
    }
    
    sdInitialized = true;
    Serial.println("Data logger initialized");
    Serial.printf("Log file: %s\n", currentLogFile.c_str());
    
    return true;
}

bool DataLogger::createNewLogFile() {
    // Generate filename with timestamp
    // Format: /data/psa_log_YYYYMMDD_HHMMSS.csv
    // Since we don't have RTC, use boot counter
    
    static int fileCounter = 0;
    char filename[64];
    
    // Find next available file number
    do {
        snprintf(filename, sizeof(filename), 
                 "/data%s_%04d%s", 
                 LOG_FILENAME_PREFIX, 
                 fileCounter++, 
                 LOG_FILE_EXTENSION);
    } while (SD.exists(filename) && fileCounter < 10000);
    
    currentLogFile = String(filename);
    
    // Open file for writing
    logFile = SD.open(currentLogFile, FILE_WRITE);
    if (!logFile) {
        return false;
    }
    
    // Write CSV header
    const char* header = "timestamp,p1,p2,o2_purity,humidity,t_ads,t_eq,state,mode\n";
    logFile.print(header);
    logFile.flush();
    
    bytesWritten = strlen(header);
    
    return true;
}

void DataLogger::log(const SensorData& sensors,
                     float t_ads,
                     float t_eq,
                     PSAState state,
                     int mode) {
    if (!sdInitialized) {
        return;
    }
    
    unsigned long now = millis();
    
    // Rate limit logging
    if (now - lastLogTime < LOG_INTERVAL_MS) {
        return;
    }
    lastLogTime = now;
    
    // Format log line
    char line[128];
    int len = snprintf(line, sizeof(line),
                       "%lu,%.1f,%.1f,%.3f,%.1f,%.1f,%.1f,%d,%d\n",
                       sensors.timestamp,
                       sensors.pressure1,
                       sensors.pressure2,
                       sensors.o2Purity,
                       sensors.humidity,
                       t_ads,
                       t_eq,
                       static_cast<int>(state),
                       mode);
    
    // Append to buffer
    appendToBuffer(line);
    logCount++;
    
    // Flush if buffer is getting full or enough time has passed
    if (bufferPos > LOG_BUFFER_SIZE - 128 || 
        now - lastFlushTime > LOG_FLUSH_INTERVAL_MS) {
        flush();
    }
}

void DataLogger::appendToBuffer(const char* data) {
    size_t len = strlen(data);
    
    // Check if data fits in buffer
    if (bufferPos + len < LOG_BUFFER_SIZE - 1) {
        memcpy(buffer + bufferPos, data, len);
        bufferPos += len;
        buffer[bufferPos] = '\0';
    } else {
        // Buffer full, write it first
        writeBuffer();
        
        // Then add new data
        memcpy(buffer, data, len);
        bufferPos = len;
        buffer[bufferPos] = '\0';
    }
}

void DataLogger::writeBuffer() {
    if (!sdInitialized || bufferPos == 0) {
        return;
    }
    
    if (!logFile) {
        // Try to reopen file
        logFile = SD.open(currentLogFile, FILE_APPEND);
        if (!logFile) {
            Serial.println("Failed to reopen log file");
            return;
        }
    }
    
    // Write buffer to file
    size_t written = logFile.print(buffer);
    bytesWritten += written;
    
    // Clear buffer
    bufferPos = 0;
    buffer[0] = '\0';
}

void DataLogger::flush() {
    writeBuffer();
    
    if (logFile) {
        logFile.flush();
    }
    
    lastFlushTime = millis();
}

void DataLogger::close() {
    flush();
    
    if (logFile) {
        logFile.close();
    }
    
    Serial.printf("Log file closed. Total bytes written: %lu\n", bytesWritten);
    Serial.printf("Total log entries: %lu\n", logCount);
}
