/*
 * tank_udf.c
 * ==========
 * Coupled tank energy balance UDF for ANSYS Fluent
 *
 * Purpose:
 *   Models a finite-volume water tank coupled to a gyroid PCM heat exchanger
 *   in a closed-loop circulation system. The tank temperature evolves according
 *   to a lumped-parameter ODE that accounts for heat exchange with the HX and
 *   thermal losses to the environment. The evolving tank temperature is fed
 *   back to the HX inlet at every timestep, closing the loop.
 *
 * Physical model:
 *   The tank is treated as a perfectly mixed lumped system. Its energy balance is:
 *
 *     M_tank * cp * dT_tank/dt = mdot * cp * (T_out - T_tank) - UA * (T_tank - T_inf)
 *
 *   where:
 *     M_tank  = mass of water in the tank [kg]
 *     cp      = specific heat of water [J/kgK]
 *     T_out   = area-weighted mean outlet temperature from the HX [K]
 *     T_tank  = current tank (and inlet) temperature [K]
 *     mdot    = total system mass flow rate [kg/s]
 *     UA      = overall heat loss conductance of tank [W/K]
 *     T_inf   = ambient temperature [K]
 *
 *   The ODE is integrated explicitly (forward Euler) using the Fluent timestep dt.
 *
 * UDF hooks used:
 *   DEFINE_INIT        -- initialises T_tank at simulation start
 *   DEFINE_PROFILE     -- sets inlet temperature BC from T_tank each iteration
 *   DEFINE_EXECUTE_AT_END -- updates T_tank ODE once per timestep, saves state
 *
 * Parallelism:
 *   The outlet face-area-weighted temperature sum is reduced across all MPI
 *   nodes using PRF_GRSUM1. T_tank is updated only on node 0 to avoid
 *   multiple updates, then broadcast to all nodes via a sum trick.
 *
 * Author: Arhan Kamdar Pande, Imperial College London, 2026
 */

#include "udf.h"
#include "sg.h"
#include <stdio.h>

/* ── Global tank state ──────────────────────────────────────────────────────
 * T_tank persists in memory across timesteps within a single Fluent session.
 * It is initialised from file (if available) or from T_IN_INIT at startup.
 * This variable is shared between all three UDF hooks below.              */
static real T_tank = 326.65;   /* Tank temperature [K] -- updated each timestep */

/* ── Physical constants ─────────────────────────────────────────────────────
 * All values specific to the experimental rig described in Section 3.      */
#define M_TANK      6.460      /* Tank water mass [kg]
                                  = rho_w * V_tank = 998 * 7e-3 - gyroid fill  */
#define U_TANK      7.1        /* Overall tank heat loss coefficient [W/m2K]
                                  fitted from static cool-down experiments      */
#define A_TANK      0.2206     /* Effective tank surface area [m2]
                                  = 2*(0.270*0.200 + 0.270*0.12 + 0.200*0.12) */
#define T_INF       293.15     /* Ambient temperature [K] = 20 degC            */
#define CP_WATER    4184.0     /* Specific heat of water [J/kgK]               */
#define MDOT_TOTAL  0.3327     /* Total system mass flow rate [kg/s] at 20 LPM
                                  = N_parallel * mdot_cell
                                  = 36.17 * 0.009198 kg/s
                                  CFD simulates one unit cell; T_out from the
                                  periodic domain is representative of all cells
                                  by the translational periodicity assumption.  */
#define T_IN_INIT   326.65     /* Initial tank/inlet temperature [K]
                                  Set to greywater temperature for charge, or
                                  cold mains temperature for discharge.         */
#define T_TANK_FILE "tank_state.txt"
                               /* Persistence file: stores T_tank between
                                  Fluent sessions so simulation can be resumed
                                  without loss of tank thermal state.           */

/* ── DEFINE_INIT: tank initialisation ──────────────────────────────────────
 * Called once at the start of each Fluent initialisation.
 * Attempts to restore T_tank from a previously saved state file; if none
 * exists, falls back to the hardcoded T_IN_INIT value.                    */
DEFINE_INIT(init_tank, domain)
{
    FILE *fp = fopen(T_TANK_FILE, "r");
    if (fp != NULL)
    {
        float saved;
        if (fscanf(fp, "%f", &saved) == 1)
        {
            /* Restore saved state -- allows resuming after closing Fluent   */
            T_tank = (real)saved;
            Message("\n[UDF] Tank state restored from file: T_tank = %.4f K\n",
                    T_tank);
        }
        else
        {
            T_tank = T_IN_INIT;
            Message("\n[UDF] Could not parse state file -- using T_IN_INIT = %.4f K\n",
                    T_tank);
        }
        fclose(fp);
    }
    else
    {
        /* No file found -- fresh start                                      */
        T_tank = T_IN_INIT;
        Message("\n[UDF] No state file found -- using T_IN_INIT = %.4f K\n",
                T_tank);
    }
}

/* ── DEFINE_PROFILE: inlet temperature boundary condition ───────────────────
 * Called every iteration for every face on the inlet boundary zone.
 * Sets the total temperature of each inlet face to the current tank
 * temperature, implementing the perfectly-mixed tank assumption: the
 * water returning from the tank to the HX inlet is always at T_tank.     */
DEFINE_PROFILE(inlet_temperature, thread, position)
{
    face_t f;
    begin_f_loop(f, thread)
    {
        F_PROFILE(f, thread, position) = T_tank;
    }
    end_f_loop(f, thread)
}

/* ── DEFINE_EXECUTE_AT_END: tank ODE update ─────────────────────────────────
 * Called once per timestep, after all inner iterations have converged.
 * Steps:
 *   1. Compute area-weighted mean outlet temperature from the HX outlet face
 *   2. Reduce partial sums across MPI nodes
 *   3. Integrate tank ODE explicitly (Euler, dt = current Fluent timestep)
 *   4. Apply physical lower bound (tank cannot cool below ambient)
 *   5. Log key quantities to console for monitoring
 *   6. Save T_tank to file for session persistence
 *   7. Broadcast updated T_tank to all MPI nodes                          */
DEFINE_EXECUTE_AT_END(update_tank)
{
    Domain *domain = Get_Domain(1);
    Thread *t_outlet;
    face_t f;

    /* Partial sums computed locally on each MPI node                       */
    real T_out_sum = 0.0;
    real area_sum  = 0.0;
    real A[ND_ND], area;

    real T_out_avg;          /* Area-weighted mean HX outlet temperature [K] */
    real dT_tank;            /* Tank temperature increment this timestep [K] */
    real T_tank_old;         /* Tank temperature at start of this timestep   */
    real dt = CURRENT_TIMESTEP;

    /* Look up the outlet boundary zone by its zone ID (set in mesh)        */
    t_outlet = Lookup_Thread(domain, 236104);

    /* --- Step 1: accumulate local face-area-weighted outlet temperature -- */
    begin_f_loop(f, t_outlet)
    {
        F_AREA(A, f, t_outlet);
        area       = NV_MAG(A);
        T_out_sum += F_T(f, t_outlet) * area;
        area_sum  += area;
    }
    end_f_loop(f, t_outlet)

    /* --- Step 2: global MPI reduction (no-op in serial) ------------------- */
    T_out_sum = PRF_GRSUM1(T_out_sum);
    area_sum  = PRF_GRSUM1(area_sum);

    /* --- Steps 3-6: performed on node 0 only to avoid duplicate updates -- */
    if (I_AM_NODE_ZERO_P)
    {
        /* Area-weighted mean outlet temperature                             */
        if (area_sum > 0.0)
            T_out_avg = T_out_sum / area_sum;
        else
            T_out_avg = T_tank;   /* Fallback if outlet has zero area       */

        T_tank_old = T_tank;

        /* Forward-Euler integration of the tank ODE:
         *   dT/dt = [mdot*cp*(T_out - T_tank) - UA*(T_tank - T_inf)] / (M*cp)
         *
         * First term:  heat delivered by returning HX water (positive when
         *              T_out > T_tank, i.e. during discharge; negative during
         *              charge when tank is hotter than HX outlet)
         * Second term: heat lost from tank to ambient environment           */
        dT_tank = dt / (M_TANK * CP_WATER) *
                  (MDOT_TOTAL * CP_WATER * (T_out_avg - T_tank)
                   - U_TANK * A_TANK * (T_tank - T_INF));

        T_tank += dT_tank;

        /* Physical lower bound: tank cannot drop below ambient             */
        if (T_tank < T_INF) T_tank = T_INF;

        /* Console log for monitoring -- one line per timestep              */
        Message("[UDF] t=%.2f s | T_tank=%.4f K | T_out=%.4f K | "
                "Q_HX=%.2f W | Q_loss=%.2f W | dT=%.5f K\n",
                CURRENT_TIME,
                T_tank,
                T_out_avg,
                MDOT_TOTAL * CP_WATER * (T_out_avg - T_tank_old),
                U_TANK * A_TANK * (T_tank_old - T_INF),
                dT_tank);

        /* Save T_tank to file for cross-session persistence               */
        FILE *fp = fopen(T_TANK_FILE, "w");
        if (fp != NULL)
        {
            fprintf(fp, "%.6f\n", (float)T_tank);
            fclose(fp);
        }
    }

    /* --- Step 7: broadcast T_tank from node 0 to all nodes ---------------
     * Trick: non-zero nodes set T_tank = 0, then global sum gives the
     * correct updated value on all nodes.                                  */
#if RP_NODE
    if (!I_AM_NODE_ZERO_P) T_tank = 0.0;
#endif
    T_tank = PRF_GRSUM1(T_tank);
}
