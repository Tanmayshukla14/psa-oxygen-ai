"""
Streamlit Dashboard for Oxygen Concentrator

Real-time monitoring and control interface for the PSA oxygen concentrator system.
Includes training visualization, simulation, and log analysis.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
import sys
import re
from pathlib import Path
from datetime import datetime

# Security Constants
MAX_FILE_SIZE_MB = 100  # Maximum file size for uploads/loading


def sanitize_path(path: Path, allowed_dir: Path) -> bool:
    """Validate path is within allowed directory to prevent path traversal."""
    try:
        resolved = path.resolve()
        allowed_resolved = allowed_dir.resolve()
        return resolved.is_relative_to(allowed_resolved)
    except (ValueError, OSError):
        return False


def sanitize_html_value(value) -> str:
    """Sanitize a value for safe HTML embedding to prevent XSS."""
    return re.sub(r'[<>&"\']', '', str(value))

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.psa_env import PSACycleEnv
from models.psa_model import PSAPhysicsModel, PSAParameters
st.set_page_config(
    page_title="O2 Concentrator Dashboard",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1E88E5, #43A047);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .status-good {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-warning {
        color: #FFC107;
        font-weight: bold;
    }
    .status-critical {
        color: #F44336;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1E88E5, #43A047);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'simulation_running' not in st.session_state:
        st.session_state.simulation_running = False
    if 'simulation_data' not in st.session_state:
        st.session_state.simulation_data = {
            'time': [], 'p1': [], 'p2': [], 'o2': [], 
            'flow': [], 't_ads': [], 't_eq': [], 'state': []
        }
    if 'env' not in st.session_state:
        st.session_state.env = None
    if 'physics' not in st.session_state:
        st.session_state.physics = None
    if 'cycle_count' not in st.session_state:
        st.session_state.cycle_count = 0


def render_header():
    """Render the main header."""
    st.markdown('<h1 class="main-header">🫁 Dual-Bed Oxygen Concentrator Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown("**AI-Powered PSA Cycle Optimization System**")
    st.markdown("---")


def render_sidebar():
    """Render the sidebar with controls."""
    with st.sidebar:
        st.header("⚙️ Control Panel")
        
        # Mode selection
        mode = st.selectbox(
            "Operating Mode",
            ["Simulation", "Training Monitor", "Log Analysis"],
            help="Select the dashboard mode"
        )
        
        st.markdown("---")
        
        # PSA Parameters
        st.subheader("📊 PSA Parameters")
        
        t_ads = st.slider(
            "Adsorption Time (s)",
            min_value=3.0, max_value=15.0, value=7.0, step=0.5,
            help="Base adsorption time for each bed"
        )
        
        t_eq = st.slider(
            "Equalization Time (s)",
            min_value=0.5, max_value=3.0, value=1.0, step=0.1,
            help="Pressure equalization time between beds"
        )
        
        st.markdown("---")
        
        # Reward weights
        st.subheader("🎯 Reward Weights")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            alpha = st.number_input("α (Purity)", value=1.0, step=0.1, min_value=0.0)
        with col2:
            beta = st.number_input("β (Flow)", value=0.5, step=0.1, min_value=0.0)
        with col3:
            gamma = st.number_input("γ (Energy)", value=0.1, step=0.1, min_value=0.0)
        
        st.markdown("---")
        
        # Safety thresholds
        st.subheader("🛡️ Safety Thresholds")
        
        o2_threshold = st.slider(
            "O2 Low Threshold (%)",
            min_value=70.0, max_value=95.0, value=85.0, step=1.0
        )
        
        p_max = st.slider(
            "Max Pressure (kPa)",
            min_value=200.0, max_value=500.0, value=300.0, step=10.0
        )
        
        return {
            'mode': mode,
            't_ads': t_ads,
            't_eq': t_eq,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'o2_threshold': o2_threshold,
            'p_max': p_max
        }


def create_gauge_chart(value, title, min_val, max_val, thresholds=None):
    """Create a gauge chart for displaying metrics."""
    if thresholds is None:
        thresholds = {'low': 0.3, 'mid': 0.7}
    
    # Prevent division by zero
    if max_val <= min_val:
        max_val = min_val + 1
    
    # Determine color based on value
    normalized = (value - min_val) / (max_val - min_val)
    if normalized < thresholds['low']:
        color = "#F44336"
    elif normalized < thresholds['mid']:
        color = "#FFC107"
    else:
        color = "#4CAF50"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title, 'font': {'size': 16}},
        number={'font': {'size': 28}},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickwidth': 1},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [min_val, min_val + (max_val-min_val)*0.3], 'color': '#FFEBEE'},
                {'range': [min_val + (max_val-min_val)*0.3, min_val + (max_val-min_val)*0.7], 'color': '#FFF3E0'},
                {'range': [min_val + (max_val-min_val)*0.7, max_val], 'color': '#E8F5E9'}
            ],
        }
    ))
    fig.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def render_simulation_mode(params):
    """Render the simulation mode dashboard."""
    st.header("🔬 Real-Time PSA Simulation")
    
    # Control buttons
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("▶️ Start Simulation", type="primary", use_container_width=True):
            st.session_state.simulation_running = True
            st.session_state.physics = PSAPhysicsModel(dt=0.1)
            st.session_state.physics.reset()
            st.session_state.simulation_data = {
                'time': [], 'p1': [], 'p2': [], 'o2': [], 
                'flow': [], 't_ads': [], 't_eq': [], 'state': []
            }
            st.session_state.cycle_count = 0
    
    with col2:
        if st.button("⏹️ Stop Simulation", use_container_width=True):
            st.session_state.simulation_running = False
    
    with col3:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.simulation_running = False
            st.session_state.simulation_data = {
                'time': [], 'p1': [], 'p2': [], 'o2': [], 
                'flow': [], 't_ads': [], 't_eq': [], 'state': []
            }
            st.session_state.cycle_count = 0
            if st.session_state.physics:
                st.session_state.physics.reset()
    
    with col4:
        speed = st.selectbox("Speed", ["1x", "2x", "5x", "10x"], index=1)
        speed_mult = int(speed.replace("x", ""))
    
    st.markdown("---")
    
    # Current state display
    if st.session_state.physics:
        state = st.session_state.physics.get_state()
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            o2_pct = state['o2_purity'] * 100
            st.plotly_chart(
                create_gauge_chart(o2_pct, "O2 Purity (%)", 21, 95, 
                                   {'low': 0.6, 'mid': 0.8}),
                use_container_width=True
            )
        
        with col2:
            st.plotly_chart(
                create_gauge_chart(state['p1'], "Bed A Pressure (kPa)", 50, 300),
                use_container_width=True
            )
        
        with col3:
            st.plotly_chart(
                create_gauge_chart(state['p2'], "Bed B Pressure (kPa)", 50, 300),
                use_container_width=True
            )
        
        with col4:
            st.plotly_chart(
                create_gauge_chart(state['flow_rate'], "Flow Rate (LPM)", 0, 5),
                use_container_width=True
            )
        
        # Status indicators
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            status_class = "status-good" if o2_pct >= params['o2_threshold'] else "status-warning" if o2_pct >= 70 else "status-critical"
            st.markdown(f"**Status:** <span class='{status_class}'>{'OK' if o2_pct >= params['o2_threshold'] else 'LOW O2'}</span>", unsafe_allow_html=True)
        with col2:
            st.metric("Cycle Count", st.session_state.cycle_count)
        with col3:
            st.metric("T_ads", f"{params['t_ads']:.1f}s")
        with col4:
            st.metric("T_eq", f"{params['t_eq']:.1f}s")
    
    st.markdown("---")
    
    # Time series plots
    if len(st.session_state.simulation_data['time']) > 0:
        df = pd.DataFrame(st.session_state.simulation_data)
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Pressure Profile', 'O2 Purity', 'Flow Rate'),
            vertical_spacing=0.08,
            shared_xaxes=True
        )
        
        # Pressure plot
        fig.add_trace(
            go.Scatter(x=df['time'], y=df['p1'], name='P1 (Bed A)', 
                      line=dict(color='#1E88E5', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df['time'], y=df['p2'], name='P2 (Bed B)', 
                      line=dict(color='#F44336', width=2)),
            row=1, col=1
        )
        
        # O2 purity plot
        fig.add_trace(
            go.Scatter(x=df['time'], y=df['o2'], name='O2 %', 
                      line=dict(color='#43A047', width=2), fill='tozeroy'),
            row=2, col=1
        )
        fig.add_hline(y=params['o2_threshold'], line_dash="dash", 
                     line_color="red", row=2, col=1, 
                     annotation_text=f"Threshold ({params['o2_threshold']}%)")
        
        # Flow rate plot
        fig.add_trace(
            go.Scatter(x=df['time'], y=df['flow'], name='Flow (LPM)', 
                      line=dict(color='#9C27B0', width=2)),
            row=3, col=1
        )
        
        fig.update_layout(
            height=600,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig.update_xaxes(title_text="Time (s)", row=3, col=1)
        fig.update_yaxes(title_text="Pressure (kPa)", row=1, col=1)
        fig.update_yaxes(title_text="O2 (%)", row=2, col=1)
        fig.update_yaxes(title_text="LPM", row=3, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Run simulation step if active
    if st.session_state.simulation_running and st.session_state.physics:
        placeholder = st.empty()
        
        # Run multiple steps
        for _ in range(speed_mult * 5):
            # Determine current phase based on cycle count
            phase = st.session_state.cycle_count % 4
            
            if phase == 0:
                # Adsorption Bed A
                for _ in range(int(params['t_ads'] * 10)):
                    st.session_state.physics.step_adsorption_bed_a(0.5)
            elif phase == 1:
                # Equalization A to B
                for _ in range(int(params['t_eq'] * 10)):
                    st.session_state.physics.step_equalization('a_to_b')
            elif phase == 2:
                # Adsorption Bed B
                for _ in range(int(params['t_ads'] * 10)):
                    st.session_state.physics.step_adsorption_bed_b(0.5)
            else:
                # Equalization B to A
                for _ in range(int(params['t_eq'] * 10)):
                    st.session_state.physics.step_equalization('b_to_a')
            
            st.session_state.cycle_count += 1
            
            # Record data
            state = st.session_state.physics.get_state()
            st.session_state.simulation_data['time'].append(state['time'])
            st.session_state.simulation_data['p1'].append(state['p1'])
            st.session_state.simulation_data['p2'].append(state['p2'])
            st.session_state.simulation_data['o2'].append(state['o2_purity'] * 100)
            st.session_state.simulation_data['flow'].append(state['flow_rate'])
            st.session_state.simulation_data['t_ads'].append(params['t_ads'])
            st.session_state.simulation_data['t_eq'].append(params['t_eq'])
            st.session_state.simulation_data['state'].append(phase)
            
            # Limit data points to prevent memory issues
            max_points = 1000
            for key in st.session_state.simulation_data:
                if len(st.session_state.simulation_data[key]) > max_points:
                    st.session_state.simulation_data[key] = st.session_state.simulation_data[key][-max_points:]
        
        time.sleep(0.1)
        st.rerun()


def render_training_monitor(params):
    """Render the training monitor dashboard."""
    st.header("🎓 RL Training Monitor")
    
    # Check for existing models
    models_dir = Path("models")
    
    if models_dir.exists():
        model_runs = sorted(models_dir.glob("ppo_psa_*"), reverse=True)
        
        if model_runs:
            st.success(f"Found {len(model_runs)} training run(s)")
            
            selected_run = st.selectbox(
                "Select Training Run",
                [r.name for r in model_runs]
            )
            
            run_path = models_dir / selected_run
            
            # Check for evaluation logs
            eval_log = run_path / "evaluations.npz"
            if eval_log.exists():
                # Security: Check file size before loading
                file_size_mb = eval_log.stat().st_size / (1024 * 1024)
                if file_size_mb > MAX_FILE_SIZE_MB:
                    st.error(f"Evaluation log file too large ({file_size_mb:.1f}MB > {MAX_FILE_SIZE_MB}MB limit)")
                else:
                    data = np.load(str(eval_log))
                    timesteps = data['timesteps']
                    results = data['results']
                    
                    mean_rewards = np.mean(results, axis=1)
                    std_rewards = np.std(results, axis=1)
                    
                    # Training curve
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timesteps, y=mean_rewards,
                        mode='lines', name='Mean Reward',
                        line=dict(color='#1E88E5', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=np.concatenate([timesteps, timesteps[::-1]]),
                        y=np.concatenate([mean_rewards + std_rewards, (mean_rewards - std_rewards)[::-1]]),
                        fill='toself', fillcolor='rgba(30, 136, 229, 0.2)',
                        line=dict(color='rgba(255,255,255,0)'),
                        name='Std Dev'
                    ))
                    fig.update_layout(
                        title="Training Progress",
                        xaxis_title="Timesteps",
                        yaxis_title="Episode Reward",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No evaluation logs found for this run")
            
            # Model info
            final_model = run_path / "final_model.zip"
            best_model = run_path / "best" / "best_model.zip"
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Final Model", "✅ Available" if final_model.exists() else "❌ Not found")
            with col2:
                st.metric("Best Model", "✅ Available" if best_model.exists() else "❌ Not found")
        else:
            st.info("No training runs found. Run `python python/training/train_ppo.py` to start training.")
    else:
        st.info("Models directory not found. Run training to create models.")
    
    st.markdown("---")
    
    # Quick training option
    st.subheader("🚀 Quick Training")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        timesteps = st.number_input("Timesteps", value=10000, step=5000, min_value=1000)
    with col2:
        n_envs = st.number_input("Parallel Envs", value=4, min_value=1, max_value=8)
    with col3:
        seed = st.number_input("Random Seed", value=42, min_value=0)
    
    if st.button("🎯 Start Training", type="primary"):
        st.warning("Training will run in a separate process. Check the terminal for progress.")
        st.code(f"python python/training/train_ppo.py --timesteps {timesteps} --n-envs {n_envs} --seed {seed}")


def render_log_analysis(params):
    """Render the log analysis dashboard."""
    st.header("📈 Log Analysis")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV Log File", type=['csv'])
    
    # Or select from data directory
    data_dir = Path("data/logs")
    if data_dir.exists():
        log_files = list(data_dir.glob("*.csv"))
        if log_files:
            selected_log = st.selectbox(
                "Or select existing log file",
                [""] + [f.name for f in log_files]
            )
            if selected_log:
                file_path = data_dir / selected_log
                # Security: Validate path stays within data_dir (prevent path traversal)
                if sanitize_path(file_path, data_dir):
                    uploaded_file = file_path
                else:
                    st.error("Invalid file path detected")
    
    if uploaded_file:
        # Load data
        try:
            if hasattr(uploaded_file, 'read'):
                df = pd.read_csv(uploaded_file, 
                                names=['timestamp', 'p1', 'p2', 'o2_purity', 
                                      'humidity', 't_ads', 't_eq', 'state', 'mode'])
            else:
                df = pd.read_csv(uploaded_file,
                                names=['timestamp', 'p1', 'p2', 'o2_purity', 
                                      'humidity', 't_ads', 't_eq', 'state', 'mode'])
            
            df['elapsed_s'] = (df['timestamp'] - df['timestamp'].iloc[0]) / 1000
            
            st.success(f"Loaded {len(df)} records")
            
            # Summary statistics
            st.subheader("📊 Summary Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Duration", f"{df['elapsed_s'].max()/60:.1f} min")
            with col2:
                st.metric("Avg O2 Purity", f"{df['o2_purity'].mean():.1f}%")
            with col3:
                st.metric("Min O2 Purity", f"{df['o2_purity'].min():.1f}%")
            with col4:
                st.metric("Max O2 Purity", f"{df['o2_purity'].max():.1f}%")
            
            # Plots
            st.subheader("📈 Time Series")
            
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Pressure', 'O2 Purity', 'Timing', 'Distributions')
            )
            
            fig.add_trace(
                go.Scatter(x=df['elapsed_s']/60, y=df['p1'], name='P1', 
                          line=dict(color='#1E88E5')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=df['elapsed_s']/60, y=df['p2'], name='P2',
                          line=dict(color='#F44336')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df['elapsed_s']/60, y=df['o2_purity'], name='O2%',
                          line=dict(color='#43A047')),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=df['elapsed_s']/60, y=df['t_ads'], name='T_ads',
                          line=dict(color='#9C27B0')),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=df['elapsed_s']/60, y=df['t_eq'], name='T_eq',
                          line=dict(color='#FF9800')),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Histogram(x=df['o2_purity'], name='O2 Distribution',
                            marker_color='#43A047'),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
            
            # Download processed data
            st.download_button(
                label="📥 Download Processed Data",
                data=df.to_csv(index=False).encode('utf-8'),
                file_name="processed_psa_data.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"Error loading data: {e}")
    else:
        st.info("Upload a CSV log file or select from existing logs to analyze.")
        
        # Show expected format
        with st.expander("Expected CSV Format"):
            st.code("""
timestamp,p1,p2,o2_purity,humidity,t_ads,t_eq,state,mode
1707200000000,150.5,100.2,88.5,45.0,7.0,1.0,0,1
1707200000100,152.3,98.5,89.2,45.1,7.0,1.0,0,1
...
            """)


def main():
    """Main dashboard entry point."""
    init_session_state()
    render_header()
    
    params = render_sidebar()
    
    # Render appropriate mode
    if params['mode'] == "Simulation":
        render_simulation_mode(params)
    elif params['mode'] == "Training Monitor":
        render_training_monitor(params)
    elif params['mode'] == "Log Analysis":
        render_log_analysis(params)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray; font-size: 0.8rem;'>"
        "Dual-Bed Oxygen Concentrator Dashboard | "
        "AI-Powered PSA Cycle Optimization"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
