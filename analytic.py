# Module file with various analytic function to initialise and 
# compare with FD solutions in main.py
# Author:   Amber te Winkel
# Email:    a.j.tewinkel@pgr.reading.ac.uk


import numpy as np
import logging

def constant(x, xmax, u=0., t=0., val=0.5):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has constant value val.
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    val : float, constant value of the function
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.full(len(x), val)
    return psi

def sine(x, xmax, u=0., t=0., shifty=0.5, ampl=0.5, shiftx=0.):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi


def sine_yshift(x, xmax, u=0., t=0., shifty=10.0, ampl=0.5, shiftx=0.3):#0.1):#2):#625):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi


def sine_xyshiftampl2(x, xmax, u=0., t=0., shifty=21.0, ampl=20., shiftx=0.3):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi


def sine_xyshiftampl3(x, xmax, u=0., t=0., shifty=51.0, ampl=50., shiftx=0.3):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi

def sine_xyshiftampl4(x, xmax, u=0., t=0., shifty=51.0, ampl=50., shiftx=0.28):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi


def sine_xyshiftampl(x, xmax, u=0., t=0., shifty=10.0, ampl=5., shiftx=0.5):
    """This function returns an array from input array x advected by velocity u for a time t.
    The initial condition has values from the function y = shifty + ampl*sin(2pi(x-shiftx)/xmax).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shifty: float, y shift of the sine wave
    ampl : float, amplitude of the sine wave
    shiftx: float, x shift of the sine wave
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    psi = shifty + ampl*np.sin(2*np.pi*(x0-shiftx)/xmax)

    return psi


def cosbell(x, xmax, u=0., t=0., shift=0., ampl=1., a=0., b=0.5):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has values from the function 
    y = 0.5*(1-cos(2pi(x-a)/(b-a))), in the range of the domain enclosed by a and b. 
    Outside of this region, the array elements are zero.
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, shift of the cosine bell
    ampl : float, amplitude of the cosine bell
    a   : float, left boundary of cosine bell
    b   : float, right boundary of cosine bell
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax

    # Define nonzero region of the cosine bell
    if a < b:
        psi = shift + ampl*np.where((x0 >= a) & (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a)/(b-a))), 0.)
    else:
        psi = shift + ampl*np.where((x0 >= a) | (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a+xmax)/(b-a+xmax))), 0.)

    return psi

def cosbell_yshift(x, xmax, u=0., t=0., shift=10., ampl=1., a=0., b=0.5):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has values from the function 
    y = 0.5*(1-cos(2pi(x-a)/(b-a))), in the range of the domain enclosed by a and b. 
    Outside of this region, the array elements are zero.
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, shift of the cosine bell
    ampl : float, amplitude of the cosine bell
    a   : float, left boundary of cosine bell
    b   : float, right boundary of cosine bell
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax

    # Define nonzero region of the cosine bell
    if a < b:
        psi = shift + ampl*np.where((x0 >= a) & (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a)/(b-a))), 0.)
    else:
        psi = shift + ampl*np.where((x0 >= a) | (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a+xmax)/(b-a+xmax))), 0.)

    return psi

def tophat(x, xmax, u=0., t=0., shift=0., ampl=1., a=0.6, b=0.8):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has output values 1 in the range
    of the domain enclosed by a and b and outside of this region, 0. This emulates a 
    step function. 
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the step 
        function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, shift of the top hat
    ampl : float, amplitude of the top hat
    a   : float, left boundary of top hat
    b   : float, right boundary of top hat
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """    
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax

    # Define nonzero region of the top hat
    if a < b:
        psi = shift + ampl*np.where((x0 >= a + 1.E-6) & (x0 <= b - 1.E-6), 1., 0.)
    else:
        psi = shift + ampl*np.where((x0 >= a + 1.E-6) | (x0 <= b - 1.E-6), 1., 0.)

    return psi


def combi(x, xmax, u=0., t=0., shift=0., ampl=1., a=0., b=0.5, c=0.6, d=0.8):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has output values 1 in the range
    of the domain enclosed by a and b and outside of this region, 0. This function is 
    a combination of the cosinebell and tophat functions.
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, shift of the cosine bell and top hat
    ampl : float, amplitude of the cosine bell and top hat
    a   : float, left boundary of cosine bell
    b   : float, right boundary of cosine bell
    c   : float, left boundary of top hat
    d   : float, right boundary of top hat
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax
    
    # Define nonzero region of the cosine bell
    if a < b:
        psi = shift + ampl*np.where((x0 >= a) & (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a)/(b-a))), 0.)
    else:
        psi = shift + ampl*np.where((x0 >= a) | (x0 <= b), 0.5*(1 - np.cos(2*np.pi*(x0-a+xmax)/(b-a+xmax))), 0.)

    # Define nonzero region of the top hat
    if c < d:
        psi = shift + ampl*np.where((x0 >= c) & (x0 <= d), 1., psi)
    else:
        psi = shift + ampl*np.where((x0 >= c) | (x0 <= d), 1., psi)

    return psi


def halfwave(x, xmax, u=0., t=0., shift=0., ampl=1., a=0.1, b=0.6):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has output values 1 in the range
    of the domain enclosed by a and b and outside of this region, 0. This function is 
    a half wave with a drop on the right edge.
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, y shift of the half wave
    ampl : float, amplitude of the half wave
    a   : float, start of smooth half wave
    b   : float, location of half wave drop
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax

    # Define nonzero region of the cosine bell
    if a < b:
        psi = shift + ampl*np.where((x0 >= a) & (x0 <= b), 0.5*(1 - np.cos(np.pi*(x0-a)/(b-a))), 0.)
    elif b < a: 
        psi = shift + ampl*np.where((x0 >= b) & (x0 <= a), 0.5*(1 - np.cos(np.pi*(x0-a+1)/(b-a))), 0.)

    return psi


def revhalfwave(x, xmax, u=0., t=0., shift=0., ampl=1., a=0.6, b=0.1):
    """
    This function returns an array from input array x and constants a and b advected 
    by velocity u for a time t. The initial condition has output values 1 in the range
    of the domain enclosed by a and b and outside of this region, 0. This function is 
    a reverse half wave - with a drop on the left edge (default a and b values are swapped, otherwise the same as halfwave()).
    --- Input ---
    x   : 1D array of floats, points to calculate the result of the function for
    xmax: float, domain size
    u   : float or 1D array of floats, velocity
    t   : float, total time
    shift: float, y shift of the half wave
    ampl : float, amplitude of the half wave
    a   : float, start of smooth half wave
    b   : float, location of half wave drop
    --- Output ---
    psi : 1D array of floats, result from function at the points defined in x
    """
    psi = np.zeros(len(x))
    x0 = (x - u*t)%xmax

    # Define nonzero region of the cosine bell
    if a < b:
        psi = shift + ampl*np.where((x0 >= a) & (x0 <= b), 0.5*(1 - np.cos(np.pi*(x0-a)/(b-a))), 0.)
    elif b < a: 
        psi = shift + ampl*np.where((x0 >= b) & (x0 <= a), 0.5*(1 - np.cos(np.pi*(x0-a+1)/(b-a))), 0.)
        
    return psi


def cotan(x):
    return -np.tan(x + np.pi/2)


def cosine_bell_x(x, xmax, u=0., t=0., xmin=0.): # Same as in 2d code when put just in x direction.
    """
    Create a 1D cosine bell profile centered at (0.5*xmax) with given radius.
    Parameters:
    - x: 1D array of coordinates
    - xmin, xmax: domain limits in x

    Returns:
    - 1D array of cosine bell values
    """
    radius = 0.15*(xmax - xmin)
    # Compute distance from the center
    r = abs(x - 0.5*xmax)
    print(radius)

    # Apply cosine bell formula
    psi = np.where(r < radius, 0.5 * (1 + np.cos(np.pi * r / radius)), 0)
    
    return psi


def rho_varuspace(x, xmax, u='1psinlx', t=0., l=1.):
    """This is the analytic solution to the advection equation with a variable velocity field in space, i.e., u=1+sin(lx), where l is real. Here we have assumed l=1."""
    psi = np.zeros(len(x))
    psi = (- np.sin(t)*np.sin(cotan(0.5*x + 0.25*np.pi)) + np.cos(t)*np.cos(cotan(0.5*x + 0.25*np.pi)))/(np.sin(x) + 1.)
    return psi


def rho_varuspacetime():
    pass


def analytic_constant(x, xmax, u=0., t=0., val=10.0):
    """Returns a constant value at default 10 for the initial condition."""
    psi = np.full(len(x), val)
    return psi


def velocity_varying_space(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. The velocity field is given by u = 5.5 + 4.5*sin(lx), where l is a real number, default 2*pi."""
    u = 5.5 + 4.5*np.sin(l*x)
    return u


def velocity_varying_space2(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. The velocity field is given by u = 5.5 + 4.5*sin(lx), where l is a real number, default 2*pi."""
    u = 2.5 + 1.5*np.sin(l*x)
    return u


def velocity_varying_space3(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. The velocity field is given by u = 5.5 + 4.5*sin(lx), where l is a real number, default 2*pi."""
    u = 2.5 + 1.5*np.sin(l*(x + 0.25))
    return u


def velocity_varying_space4(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. The velocity field is given by u = 5.5 + 4.5*sin(lx), where l is a real number, default 2*pi."""
    u = 20 - 18*(np.sin(l*(x+0.25))+1)**0.1
    return u


def velocity_varying_space5(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. The velocity field is given by u = 5.5 + 4.5*sin(lx), where l is a real number, default 2*pi."""
    u = 10.3 + 9.7*np.sin(l*(x + 0.25))
    return u


def velocity_varying_space6(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. This gives a Courant number always lower than 1 for dt=0.01 and dx=0.025"""
    u = 1.5 + 0.5*np.sin(l*(x + 0.25))
    return u


def velocity_varying_space7(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. This gives a Courant number always lower than 1 for dt=0.01 and dx=0.025"""
    u = 5.5 + 4.5*(np.sin(2*np.pi*(x+0.25)))

    return u

def velocity_varying_space8(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. This gives a Courant number always lower than 1 for dt=0.01 and dx=0.025"""
    u = 6.75 + 5.75*np.sin(2*np.pi*(x+0.25))
    
    return u


def velocity_varying_space9(x, l=2.*np.pi):
    """This function returns a velocity field that is varying in space. This gives a Courant number always lower than 1 for dt=0.01 and dx=0.025"""
    u = 20. + 19.*(np.sin(2*np.pi*(x+0.25)))#5.5 + 4.5*(np.sin(2*np.pi*(x+0.25)))

    return u


def velocity_varying_time_space(nt, dt, x):
    """Velocity varying in time and space. Returns velocity halfway in the time step."""
    u = np.zeros((nt,len(x)))
    for it in range(nt):
        u[it] = (1. + np.sin(2.*np.pi*dt*(it+0.5)))*(1.5 + 0.5*np.sin(2*np.pi*(x + 0.25))) # time period for this is 1
    
    return u


def velocity_varying_time_space2(nt, dt, x):
    """Velocity varying in time and space. Returns velocity halfway in the time step."""
    u = np.zeros((nt,len(x)))
    for it in range(nt):
        u[it] = (2.5 + 0.5*np.sin(2*np.pi*(x + 0.25 + dt*(it+0.5)))) # time period for this is 1
    
    return u


def velocity_varying_time(nt, dt, x):
    """Velocity varying in just time. Returns velocity halfway in the time step."""
    u = np.zeros((nt,len(x)))
    for it in range(nt):
        u[it] = 1. + np.sin(2.*np.pi*dt*(it+0.5)) # time period for this is 1
        #u[it] = 10. + 10.*np.sin(2.*np.pi*dt*(it+0.5))
        logging.info(f'u at time step {it+0.5} = {u[it,0]}')

    return u


def velocity_varying_time_space_swift_2Dnondiv(nt, dt, x):
    """Velocity setting used in the Bendall and Kent (2025) SWIFT paper. 
    u0   : set for AdImEx time stepping
    """
    u_x = np.zeros((nt, len(x)))
    xmax = 1.#1000.#1. # adjusted from paper (L_x in paper)
    ymax = xmax # adjusted from paper (L_y in paper)
    u0 = 10. #10./1000.*xmax #ms-1 #1.#0.1 #1.#0. # set for AdImEx time stepping? NO !!! # to be adjusted from paper?
    T = 100. # s# period # adjusted from paper # assume dt=0.01 with this? need to check time step in paper
    for it in range(nt):
        t = (it+0.5)*dt # +0.5 for velocity at the half level in time for second-order accuracy
        x_prime = x + 0.5*xmax - u0*t
        y_prime = 0.75*ymax - u0*t
        u_x[it] = u0*np.sin(np.pi*x_prime/xmax)*np.sin(np.pi*x_prime/xmax)*np.sin(2.*np.pi*y_prime/ymax)*np.cos(np.pi*t/T) + u0

    return u_x


def velocity_varying_time_space_swift_2Ddiv(nt, dt, x):
    """Velocity setting used in the Bendall and Kent (2025) SWIFT paper. 
    u0   : set for AdImEx time stepping
    """
    u_x = np.zeros((nt, len(x)))
    xmax = 1000.#1. # adjusted from paper (L_x in paper)
    ymax = xmax # adjusted from paper (L_y in paper)
    u0 = 10. #ms-1 #1.#0.1 #1.#0. # set for AdImEx time stepping? NO !!! # to be adjusted from paper?
    T = 100. # s# period # adjusted from paper # assume dt=0.01 with this? need to check time step in paper
    for it in range(nt):
        t = (it+0.5)*dt # +0.5 for velocity at the half level in time for second-order accuracy
        x_prime = x + 0.5*xmax - u0*t
        y_prime = 0.75*ymax - u0*t
        u_x[it] = 0.5*u0*np.sin(np.pi*x_prime/xmax)*np.sin(np.pi*x_prime/xmax)*np.sin(2.*np.pi*y_prime/ymax)*np.cos(np.pi*t/T) + u0

    return u_x


def velocity_varying_time_space_swift_sin6(nt, dt, x):
    """Velocity setting used in the Bendall and Kent (2025) SWIFT paper. 
    u0   : set for AdImEx time stepping
    """
    u_x = np.zeros((nt, len(x)))
    xmax = 1000.#1. # adjusted from paper (L_x in paper)
    ymax = xmax # adjusted from paper (L_y in paper)
    u0 = 10. #ms-1 #1.#0.1 #1.#0. # set for AdImEx time stepping? NO !!! # to be adjusted from paper?
    T = 100. # s# period # adjusted from paper # assume dt=0.01 with this? need to check time step in paper
    for it in range(nt):
        t = (it+0.5)*dt # +0.5 for velocity at the half level in time for second-order accuracy
        x_prime = x + 0.5*xmax - u0*t
        y_prime = 0.75*ymax - u0*t
        u_x[it] = u0*np.sin(np.pi*x_prime/xmax)**6*np.sin(2.*np.pi*y_prime/ymax)*np.cos(np.pi*t/T) + u0

    return u_x


def sine_swift(x, xmax, u_dummy=0., t_dummy=0.):
    """Initial condition for the sine wave field (m in paper) in Bendall and Kent (2025) SWIFT paper (see Appendix B, sine wave initial condition).
    x    : points in domain to calculate m for
    xmax : domain size (L_x in paper)
    """
    m_ref = 0.5 # kg/kg
    m_mag = 0.5 # kg/kg
    y_sine = 1. # 1D version setting. Check whether correct.!!!
    m = m_ref + m_mag*np.sin(2.*np.pi*x/xmax)*y_sine
    return m


def double_square(x, xmax, u_dummy, t_dummy):
    """Initial condition based on the double slotted cylinders from Bendall and Kent (2025). Numbers are adjusted to give a nice spacing between the two square waves."""
    m_c = 1. #kgkg-1
    m = np.zeros(len(x))
    center1 = 0.3*xmax
    center2 = 0.7*xmax
    radius = 0.08*xmax
    min_distance_to_a_center = np.minimum(np.abs(x-center1), np.abs(x-center2))
    m = np.where(min_distance_to_a_center < radius, m_c, 0.)
    return m