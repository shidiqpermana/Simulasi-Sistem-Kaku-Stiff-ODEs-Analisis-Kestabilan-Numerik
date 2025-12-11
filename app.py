"""
Streamlit App untuk Analisis Robertson's Stiff ODE Problem
Aplikasi interaktif untuk menganalisis sistem persamaan diferensial kaku Robertson
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time
import pandas as pd

# Konfigurasi halaman
st.set_page_config(
    page_title="Robertson's Stiff ODE Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set style untuk matplotlib
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')

# ============================================================================
# DEFINISI FUNGSI
# ============================================================================

def robertson_ode(t, y):
    """
    Definisi fungsi persamaan diferensial Robertson's Stiff ODE Problem.
    """
    y1, y2, y3 = y
    
    dydt = np.array([
        -0.04 * y1 + 1e4 * y2 * y3,
        0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2**2,
        3e7 * y2**2
    ])
    
    return dydt

def robertson_jacobian(t, y):
    """
    Matriks Jacobian analitis untuk Robertson's ODE.
    """
    y1, y2, y3 = y
    
    J = np.array([
        [-0.04,          1e4 * y3,       1e4 * y2],
        [0.04,           -1e4 * y3 - 6e7 * y2,  -1e4 * y2],
        [0.0,            6e7 * y2,       0.0]
    ])
    
    return J

def euler_explicit(ode_func, t_span, y0, dt):
    """
    Implementasi Metode Euler eksplisit.
    """
    t_start, t_end = t_span
    t = np.arange(t_start, t_end + dt, dt)
    n_steps = len(t)
    
    y = np.zeros((n_steps, len(y0)))
    y[0] = y0.copy()
    
    for i in range(n_steps - 1):
        dydt = ode_func(t[i], y[i])
        y[i+1] = y[i] + dt * dydt
        
        # Deteksi blow-up
        if np.any(np.isnan(y[i+1])) or np.any(np.abs(y[i+1]) > 1e10):
            return t[:i+2], y[:i+2]
    
    return t, y

def run_solver(method, t_span, y0, use_jacobian=True, rtol=1e-4, atol=1e-6, t_eval_points=None):
    """
    Menjalankan solve_ivp dengan metode tertentu.
    """
    kwargs = {
        'method': method,
        'rtol': rtol,
        'atol': atol
    }
    
    if t_eval_points is not None:
        kwargs['t_eval'] = t_eval_points
    
    if use_jacobian and method in ['BDF', 'Radau']:
        kwargs['jac'] = robertson_jacobian
    
    start_time = time.time()
    sol = solve_ivp(robertson_ode, t_span, y0, **kwargs)
    elapsed_time = time.time() - start_time
    
    return {
        'solution': sol,
        'time': elapsed_time,
        'method': method,
        'nfev': sol.nfev,
        'njev': sol.njev if hasattr(sol, 'njev') else 0,
        'nlu': sol.nlu if hasattr(sol, 'nlu') else 0,
        'status': sol.status,
        'message': sol.message
    }

# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

def main():
    st.title("📊 Analisis Robertson's Stiff ODE Problem")
    st.markdown("""
    Aplikasi interaktif untuk menganalisis sistem persamaan diferensial kaku (stiff) Robertson.
    
    Sistem persamaan:
    - $\\frac{dy_1}{dt} = -0.04 y_1 + 10^4 y_2 y_3$
    - $\\frac{dy_2}{dt} = 0.04 y_1 - 10^4 y_2 y_3 - 3 \\times 10^7 y_2^2$
    - $\\frac{dy_3}{dt} = 3 \\times 10^7 y_2^2$
    """)
    
    # Sidebar untuk kontrol
    st.sidebar.header("⚙️ Pengaturan")
    
    # Parameter simulasi
    t_end = st.sidebar.slider(
        "Waktu akhir (t_end)",
        min_value=10.0,
        max_value=5000.0,
        value=1000.0,
        step=100.0,
        help="Interval waktu simulasi [0, t_end]"
    )
    
    n_points = st.sidebar.slider(
        "Jumlah titik evaluasi",
        min_value=100,
        max_value=1000,
        value=500,
        step=50,
        help="Jumlah titik untuk plotting"
    )
    
    rtol = st.sidebar.select_slider(
        "Relative Tolerance",
        options=[1e-3, 1e-4, 1e-5, 1e-6],
        value=1e-4,
        format_func=lambda x: f"{x:.0e}",
        help="Toleransi relatif untuk solver"
    )
    
    atol = st.sidebar.select_slider(
        "Absolute Tolerance",
        options=[1e-5, 1e-6, 1e-7, 1e-8],
        value=1e-6,
        format_func=lambda x: f"{x:.0e}",
        help="Toleransi absolut untuk solver"
    )
    
    # Kondisi awal
    st.sidebar.subheader("Kondisi Awal")
    y1_0 = st.sidebar.number_input("y₁(0)", value=1.0, step=0.1)
    y2_0 = st.sidebar.number_input("y₂(0)", value=0.0, step=0.1)
    y3_0 = st.sidebar.number_input("y₃(0)", value=0.0, step=0.1)
    
    y0 = np.array([y1_0, y2_0, y3_0])
    t_span = (0.0, t_end)
    t_eval = np.logspace(-2, np.log10(t_end), n_points)
    
    # Tab untuk berbagai analisis
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏠 Beranda",
        "💥 Ketidakstabilan Euler",
        "🔬 Perbandingan Solver",
        "📈 Visualisasi Lengkap"
    ])
    
    # TAB 1: BERANDA
    with tab1:
        st.header("Tentang Sistem Robertson's ODE")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Karakteristik Sistem")
            st.markdown("""
            - **Sistem Stiff**: Memiliki konstanta waktu yang sangat berbeda
            - **Kondisi Awal**: $y(0) = [1, 0, 0]$
            - **Interval Waktu**: $t \\in [0, t_{end}]$
            - **Jacobian**: Tersedia untuk solver implisit
            """)
        
        with col2:
            st.subheader("Metode Solver")
            st.markdown("""
            - **RK45**: Runge-Kutta 4/5 (Eksplisit)
            - **BDF**: Backward Differentiation Formula (Implisit)
            - **Radau**: Implisit untuk sistem stiff
            """)
        
        st.info("💡 Gunakan tab di atas untuk melihat analisis lengkap!")
    
    # TAB 2: KETIDAKSTABILAN EULER
    with tab2:
        st.header("💥 Demonstrasi Ketidakstabilan Metode Euler")
        
        st.markdown("""
        Metode Euler eksplisit dengan step size besar akan mengalami **blow-up** 
        pada sistem stiff seperti Robertson's ODE.
        """)
        
        dt_euler = st.slider(
            "Step size (Δt) untuk Euler",
            min_value=0.1,
            max_value=2.0,
            value=1.0,
            step=0.1
        )
        
        t_span_euler = (0.0, min(10.0, t_end))
        
        if st.button("🚀 Jalankan Metode Euler", type="primary"):
            with st.spinner("Menjalankan Metode Euler..."):
                t_euler, y_euler = euler_explicit(robertson_ode, t_span_euler, y0, dt_euler)
            
            st.success(f"Simulasi selesai! Blow-up terdeteksi pada t = {t_euler[-1]:.2f}")
            
            # Grafik
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot linear scale
            ax1 = axes[0]
            ax1.plot(t_euler, y_euler[:, 0], 'b-', label='$y_1$', linewidth=2)
            ax1.plot(t_euler, y_euler[:, 1], 'r-', label='$y_2$', linewidth=2)
            ax1.plot(t_euler, y_euler[:, 2], 'g-', label='$y_3$', linewidth=2)
            ax1.set_xlabel('Waktu $t$', fontsize=12)
            ax1.set_ylabel('Nilai $y_i(t)$', fontsize=12)
            ax1.set_title('Ketidakstabilan Metode Euler - Skala Linear', fontsize=14, fontweight='bold')
            ax1.legend(loc='best', fontsize=11)
            ax1.grid(True, alpha=0.3)
            
            # Plot log scale
            ax2 = axes[1]
            ax2.semilogy(t_euler, np.abs(y_euler[:, 0]) + 1e-10, 'b-', label='$|y_1|$', linewidth=2)
            ax2.semilogy(t_euler, np.abs(y_euler[:, 1]) + 1e-10, 'r-', label='$|y_2|$', linewidth=2)
            ax2.semilogy(t_euler, np.abs(y_euler[:, 2]) + 1e-10, 'g-', label='$|y_3|$', linewidth=2)
            ax2.set_xlabel('Waktu $t$', fontsize=12)
            ax2.set_ylabel('$|y_i(t)|$ (log scale)', fontsize=12)
            ax2.set_title('Ketidakstabilan Metode Euler - Skala Logaritmik', fontsize=14, fontweight='bold')
            ax2.legend(loc='best', fontsize=11)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.warning("⚠️ Metode Euler eksplisit dengan Δt besar mengalami BLOW-UP karena sistem ini sangat kaku (stiff).")
    
    # TAB 3: PERBANDINGAN SOLVER
    with tab3:
        st.header("🔬 Perbandingan Solver scipy.integrate.solve_ivp")
        
        st.markdown("""
        Bandingkan kinerja berbagai solver untuk sistem stiff ini.
        """)
        
        # Pilihan solver
        col1, col2, col3 = st.columns(3)
        run_rk45 = col1.checkbox("RK45", value=True)
        run_bdf = col2.checkbox("BDF", value=True)
        run_radau = col3.checkbox("Radau", value=True)
        
        if st.button("🚀 Jalankan Semua Solver", type="primary"):
            results = {}
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # RK45
            if run_rk45:
                status_text.text("Menjalankan RK45...")
                results['RK45'] = run_solver('RK45', t_span, y0, use_jacobian=False, 
                                            rtol=rtol, atol=atol, t_eval_points=t_eval)
                progress_bar.progress(33)
            
            # BDF
            if run_bdf:
                status_text.text("Menjalankan BDF...")
                results['BDF'] = run_solver('BDF', t_span, y0, use_jacobian=True, 
                                           rtol=rtol, atol=atol, t_eval_points=t_eval)
                progress_bar.progress(66)
            
            # Radau
            if run_radau:
                status_text.text("Menjalankan Radau...")
                results['Radau'] = run_solver('Radau', t_span, y0, use_jacobian=True, 
                                             rtol=rtol, atol=atol, t_eval_points=t_eval)
                progress_bar.progress(100)
            
            progress_bar.empty()
            status_text.empty()
            
            if results:
                st.success("✅ Semua solver selesai!")
                
                # Tabel kinerja
                st.subheader("📊 Tabel Kinerja Solver")
                performance_data = []
                for method in results.keys():
                    perf = results[method]
                    performance_data.append({
                        'Solver': method,
                        'Waktu Komputasi (s)': f"{perf['time']:.6f}",
                        'Jumlah Evaluasi Fungsi': perf['nfev'],
                        'Jumlah Evaluasi Jacobian': perf['njev'],
                        'Status': perf['message']
                    })
                
                df_performance = pd.DataFrame(performance_data)
                st.dataframe(df_performance, use_container_width=True)
                
                # Grafik perbandingan
                st.subheader("📈 Grafik Perbandingan Solusi")
                
                colors = {'RK45': 'blue', 'BDF': 'red', 'Radau': 'green'}
                linestyles = {'RK45': '-', 'BDF': '--', 'Radau': '-.'}
                
                # Plot per variabel
                fig, axes = plt.subplots(3, 1, figsize=(14, 12))
                
                for idx, (ax, y_idx, label) in enumerate(zip(axes, [0, 1, 2], ['$y_1$', '$y_2$', '$y_3$'])):
                    for method in results.keys():
                        sol = results[method]['solution']
                        ax.plot(sol.t, sol.y[y_idx], 
                               color=colors[method], 
                               linestyle=linestyles[method],
                               linewidth=2, 
                               label=f'{method}',
                               alpha=0.8)
                    
                    ax.set_xlabel('Waktu $t$', fontsize=12)
                    ax.set_ylabel(f'{label}', fontsize=12)
                    ax.set_title(f'Perbandingan Solusi {label}', fontsize=13, fontweight='bold')
                    ax.legend(loc='best', fontsize=11)
                    ax.grid(True, alpha=0.3)
                    
                    if y_idx == 1:
                        ax.set_yscale('log')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Grafik gabungan
                st.subheader("📉 Grafik Gabungan Semua Solusi")
                fig2, ax = plt.subplots(figsize=(14, 8))
                
                for method in results.keys():
                    sol = results[method]['solution']
                    ax.plot(sol.t, sol.y[0], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2.5, 
                           label=f'{method} - $y_1$',
                           alpha=0.8)
                    ax.plot(sol.t, sol.y[1], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2, 
                           label=f'{method} - $y_2$',
                           alpha=0.6)
                    ax.plot(sol.t, sol.y[2], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2, 
                           label=f'{method} - $y_3$',
                           alpha=0.6)
                
                ax.set_xlabel('Waktu $t$', fontsize=13)
                ax.set_ylabel('Nilai $y_i(t)$', fontsize=13)
                ax.set_title('Perbandingan Solusi Robertson\'s Stiff ODE', 
                            fontsize=14, fontweight='bold')
                ax.legend(loc='best', fontsize=10, ncol=3)
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')
                
                plt.tight_layout()
                st.pyplot(fig2)
                
                # Visualisasi kinerja
                st.subheader("⚡ Perbandingan Kinerja")
                fig3, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                methods_list = list(results.keys())
                times = [results[m]['time'] for m in methods_list]
                nfevs = [results[m]['nfev'] for m in methods_list]
                
                # Plot waktu komputasi
                ax1 = axes[0]
                bars1 = ax1.bar(methods_list, times, 
                               color=[colors[m] for m in methods_list], 
                               alpha=0.7, edgecolor='black', linewidth=1.5)
                ax1.set_ylabel('Waktu Komputasi (s)', fontsize=12)
                ax1.set_title('Perbandingan Waktu Komputasi', fontsize=13, fontweight='bold')
                ax1.grid(True, alpha=0.3, axis='y')
                for bar, time_val in zip(bars1, times):
                    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                            f'{time_val:.4f}s', ha='center', va='bottom', 
                            fontsize=10, fontweight='bold')
                
                # Plot jumlah evaluasi fungsi
                ax2 = axes[1]
                bars2 = ax2.bar(methods_list, nfevs, 
                               color=[colors[m] for m in methods_list], 
                               alpha=0.7, edgecolor='black', linewidth=1.5)
                ax2.set_ylabel('Jumlah Evaluasi Fungsi', fontsize=12)
                ax2.set_title('Perbandingan Jumlah Evaluasi Fungsi', fontsize=13, fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='y')
                for bar, nfev in zip(bars2, nfevs):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                            f'{nfev}', ha='center', va='bottom', 
                            fontsize=10, fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig3)
                
                # Kesimpulan
                st.subheader("💡 Kesimpulan")
                fastest = min(methods_list, key=lambda m: results[m]['time'])
                most_efficient = min(methods_list, key=lambda m: results[m]['nfev'])
                
                st.info(f"""
                - **Solver tercepat**: {fastest} ({results[fastest]['time']:.6f} s)
                - **Solver paling efisien** (paling sedikit evaluasi): {most_efficient} ({results[most_efficient]['nfev']} evaluasi)
                - Untuk sistem stiff seperti Robertson's ODE, gunakan solver implisit (BDF/Radau)
                """)
    
    # TAB 4: VISUALISASI LENGKAP
    with tab4:
        st.header("📈 Visualisasi Lengkap")
        st.markdown("""
        Jalankan semua analisis sekaligus untuk mendapatkan gambaran lengkap.
        """)
        
        if st.button("🚀 Jalankan Analisis Lengkap", type="primary"):
            with st.spinner("Menjalankan analisis lengkap..."):
                # 1. Euler
                t_span_euler = (0.0, min(10.0, t_end))
                t_euler, y_euler = euler_explicit(robertson_ode, t_span_euler, y0, 1.0)
                
                # 2. Semua solver
                results = {}
                if run_rk45:
                    results['RK45'] = run_solver('RK45', t_span, y0, use_jacobian=False, 
                                                rtol=rtol, atol=atol, t_eval_points=t_eval)
                if run_bdf:
                    results['BDF'] = run_solver('BDF', t_span, y0, use_jacobian=True, 
                                               rtol=rtol, atol=atol, t_eval_points=t_eval)
                if run_radau:
                    results['Radau'] = run_solver('Radau', t_span, y0, use_jacobian=True, 
                                                 rtol=rtol, atol=atol, t_eval_points=t_eval)
            
            st.success("✅ Analisis lengkap selesai!")
            
            # Tampilkan semua visualisasi
            if results:
                # Grafik gabungan semua
                st.subheader("📊 Grafik Perbandingan Lengkap")
                fig, ax = plt.subplots(figsize=(14, 8))
                
                colors = {'RK45': 'blue', 'BDF': 'red', 'Radau': 'green'}
                linestyles = {'RK45': '-', 'BDF': '--', 'Radau': '-.'}
                
                for method in results.keys():
                    sol = results[method]['solution']
                    ax.plot(sol.t, sol.y[0], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2.5, 
                           label=f'{method} - $y_1$',
                           alpha=0.8)
                    ax.plot(sol.t, sol.y[1], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2, 
                           label=f'{method} - $y_2$',
                           alpha=0.6)
                    ax.plot(sol.t, sol.y[2], 
                           color=colors[method], 
                           linestyle=linestyles[method],
                           linewidth=2, 
                           label=f'{method} - $y_3$',
                           alpha=0.6)
                
                ax.set_xlabel('Waktu $t$', fontsize=13)
                ax.set_ylabel('Nilai $y_i(t)$', fontsize=13)
                ax.set_title('Perbandingan Solusi Robertson\'s Stiff ODE', 
                            fontsize=14, fontweight='bold')
                ax.legend(loc='best', fontsize=10, ncol=3)
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Tabel kinerja
                st.subheader("📋 Tabel Kinerja")
                performance_data = []
                for method in results.keys():
                    perf = results[method]
                    performance_data.append({
                        'Solver': method,
                        'Waktu (s)': f"{perf['time']:.6f}",
                        'Evaluasi Fungsi': perf['nfev'],
                        'Evaluasi Jacobian': perf['njev']
                    })
                
                df = pd.DataFrame(performance_data)
                st.dataframe(df, use_container_width=True)

if __name__ == "__main__":
    main()

