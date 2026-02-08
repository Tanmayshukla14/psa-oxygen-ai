/*
 * Valve Controller Header
 * 
 * State machine for controlling the 5 solenoid valves in a dual-bed PSA system.
 */

#ifndef VALVE_CONTROLLER_H
#define VALVE_CONTROLLER_H

#include <Arduino.h>
#include "config.h"

/**
 * PSA Cycle States
 * 
 * The dual-bed PSA system cycles through 4 states:
 * 1. ADSORPTION_BED_A: Bed A adsorbs N2, Bed B regenerates
 * 2. EQUALIZATION_A_TO_B: Pressure equalization from A to B
 * 3. ADSORPTION_BED_B: Bed B adsorbs N2, Bed A regenerates
 * 4. EQUALIZATION_B_TO_A: Pressure equalization from B to A
 */
enum class PSAState {
    ADSORPTION_BED_A = 0,
    EQUALIZATION_A_TO_B = 1,
    ADSORPTION_BED_B = 2,
    EQUALIZATION_B_TO_A = 3
};

/**
 * Valve identifiers
 */
enum class Valve {
    INLET_A = 0,
    INLET_B = 1,
    EXHAUST_A = 2,
    EXHAUST_B = 3,
    EQUALIZATION = 4
};

/**
 * Valve Controller Class
 * 
 * Manages the state machine for PSA cycle valve control.
 */
class ValveController {
public:
    /**
     * Initialize the valve controller
     */
    void begin();
    
    /**
     * Run one PSA cycle with specified timing
     * 
     * @param t_ads Adsorption time in seconds
     * @param t_eq Equalization time in seconds
     * @return Current PSA state
     */
    PSAState runCycle(float t_ads, float t_eq);
    
    /**
     * Set individual valve state
     * 
     * @param valve Valve identifier
     * @param open True to open valve, false to close
     */
    void setValve(Valve valve, bool open);
    
    /**
     * Get current valve state
     * 
     * @param valve Valve identifier
     * @return True if valve is open
     */
    bool getValveState(Valve valve) const;
    
    /**
     * Get current PSA state
     */
    PSAState getCurrentState() const { return currentState; }
    
    /**
     * Check if at the start of a new phase
     */
    bool isPhaseStart() const { return phaseJustStarted; }
    
    /**
     * Perform safe shutdown - close all valves
     */
    void safeShutdown();
    
    /**
     * Set all valves to a specific state pattern
     * 
     * @param inletA Inlet A state
     * @param inletB Inlet B state
     * @param exhaustA Exhaust A state
     * @param exhaustB Exhaust B state
     * @param equalization Equalization valve state
     */
    void setValvePattern(bool inletA, bool inletB, 
                         bool exhaustA, bool exhaustB, 
                         bool equalization);

private:
    // Current PSA state
    PSAState currentState;
    
    // Valve pin mappings
    const int valvePins[5] = {
        PIN_VALVE_INLET_A,
        PIN_VALVE_INLET_B,
        PIN_VALVE_EXHAUST_A,
        PIN_VALVE_EXHAUST_B,
        PIN_VALVE_EQUALIZATION
    };
    
    // Valve states (true = open)
    bool valveStates[5] = {false, false, false, false, false};
    
    // Timing tracking
    unsigned long phaseStartTime;
    float currentPhaseDuration;
    bool phaseJustStarted;
    
    /**
     * Transition to next PSA state
     */
    void transitionToNextState();
    
    /**
     * Configure valves for the current state
     */
    void configureValvesForState();
    
    /**
     * Apply valve state to hardware
     */
    void applyValveState(int valveIndex, bool open);
};

#endif // VALVE_CONTROLLER_H
