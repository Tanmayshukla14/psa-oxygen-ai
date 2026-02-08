/*
 * Valve Controller Implementation
 * 
 * State machine for controlling the 5 solenoid valves in a dual-bed PSA system.
 */

#include "valve_controller.h"

void ValveController::begin() {
    // Initialize valve pins as outputs
    for (int i = 0; i < 5; i++) {
        pinMode(valvePins[i], OUTPUT);
        digitalWrite(valvePins[i], LOW);  // All valves closed initially
        valveStates[i] = false;
    }
    
    // Initialize state machine
    currentState = PSAState::ADSORPTION_BED_A;
    phaseStartTime = millis();
    currentPhaseDuration = GOLDEN_CYCLE_T_ADS * 1000;  // Default duration
    phaseJustStarted = true;
    
    // Configure initial valve state
    configureValvesForState();
    
    Serial.println("Valve controller initialized");
}

PSAState ValveController::runCycle(float t_ads, float t_eq) {
    unsigned long currentTime = millis();
    unsigned long elapsedTime = currentTime - phaseStartTime;
    
    // Determine current phase duration
    float phaseDuration;
    if (currentState == PSAState::ADSORPTION_BED_A || 
        currentState == PSAState::ADSORPTION_BED_B) {
        phaseDuration = t_ads * 1000;  // Convert to ms
    } else {
        phaseDuration = t_eq * 1000;
    }
    
    phaseJustStarted = false;
    
    // Check if phase is complete
    if (elapsedTime >= phaseDuration) {
        transitionToNextState();
        phaseStartTime = currentTime;
        phaseJustStarted = true;
        
        // Configure valves for new state
        configureValvesForState();
    }
    
    return currentState;
}

void ValveController::transitionToNextState() {
    switch (currentState) {
        case PSAState::ADSORPTION_BED_A:
            currentState = PSAState::EQUALIZATION_A_TO_B;
            break;
        case PSAState::EQUALIZATION_A_TO_B:
            currentState = PSAState::ADSORPTION_BED_B;
            break;
        case PSAState::ADSORPTION_BED_B:
            currentState = PSAState::EQUALIZATION_B_TO_A;
            break;
        case PSAState::EQUALIZATION_B_TO_A:
            currentState = PSAState::ADSORPTION_BED_A;
            break;
    }
}

void ValveController::configureValvesForState() {
    /*
     * Valve Configuration for each PSA state:
     * 
     * ADSORPTION_BED_A:
     *   - Inlet A: OPEN (compressed air enters Bed A)
     *   - Inlet B: CLOSED
     *   - Exhaust A: CLOSED
     *   - Exhaust B: OPEN (Bed B regenerates)
     *   - Equalization: CLOSED
     * 
     * EQUALIZATION_A_TO_B:
     *   - Inlet A: CLOSED
     *   - Inlet B: CLOSED
     *   - Exhaust A: CLOSED
     *   - Exhaust B: CLOSED
     *   - Equalization: OPEN (pressure transfer)
     * 
     * ADSORPTION_BED_B:
     *   - Inlet A: CLOSED
     *   - Inlet B: OPEN (compressed air enters Bed B)
     *   - Exhaust A: OPEN (Bed A regenerates)
     *   - Exhaust B: CLOSED
     *   - Equalization: CLOSED
     * 
     * EQUALIZATION_B_TO_A:
     *   - Inlet A: CLOSED
     *   - Inlet B: CLOSED
     *   - Exhaust A: CLOSED
     *   - Exhaust B: CLOSED
     *   - Equalization: OPEN (pressure transfer)
     */
    
    switch (currentState) {
        case PSAState::ADSORPTION_BED_A:
            setValvePattern(true, false, false, true, false);
            break;
            
        case PSAState::EQUALIZATION_A_TO_B:
            setValvePattern(false, false, false, false, true);
            break;
            
        case PSAState::ADSORPTION_BED_B:
            setValvePattern(false, true, true, false, false);
            break;
            
        case PSAState::EQUALIZATION_B_TO_A:
            setValvePattern(false, false, false, false, true);
            break;
    }
}

void ValveController::setValvePattern(bool inletA, bool inletB,
                                       bool exhaustA, bool exhaustB,
                                       bool equalization) {
    // Add small delay between valve switches to prevent pressure spikes
    setValve(Valve::INLET_A, inletA);
    delay(VALVE_SWITCH_DELAY_MS / 5);
    
    setValve(Valve::INLET_B, inletB);
    delay(VALVE_SWITCH_DELAY_MS / 5);
    
    setValve(Valve::EXHAUST_A, exhaustA);
    delay(VALVE_SWITCH_DELAY_MS / 5);
    
    setValve(Valve::EXHAUST_B, exhaustB);
    delay(VALVE_SWITCH_DELAY_MS / 5);
    
    setValve(Valve::EQUALIZATION, equalization);
    delay(VALVE_SWITCH_DELAY_MS / 5);
}

void ValveController::setValve(Valve valve, bool open) {
    int index = static_cast<int>(valve);
    
    if (index >= 0 && index < 5) {
        valveStates[index] = open;
        applyValveState(index, open);
    }
}

bool ValveController::getValveState(Valve valve) const {
    int index = static_cast<int>(valve);
    
    if (index >= 0 && index < 5) {
        return valveStates[index];
    }
    return false;
}

void ValveController::applyValveState(int valveIndex, bool open) {
    // Solenoid valves are typically normally closed
    // HIGH = energized = open
    digitalWrite(valvePins[valveIndex], open ? HIGH : LOW);
}

void ValveController::safeShutdown() {
    Serial.println("Valve controller: SAFE SHUTDOWN");
    
    // Close all valves immediately
    for (int i = 0; i < 5; i++) {
        digitalWrite(valvePins[i], LOW);
        valveStates[i] = false;
    }
    
    // Reset state
    currentState = PSAState::ADSORPTION_BED_A;
}
