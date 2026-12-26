"""From drone photographs to a mosaic: everything that happens before the recognition engine.

===============  ==========================================================================================
``metadata``     position, height, camera angles, lens and time of a photograph, from its own tags
``camera``       lens distortion, camera tilt, and the bending of light at the water surface
``sun``          where the sun stands, and where its reflection falls in a photograph
``glare``        finds and removes sun glitter and the ripple pattern; weight of what is left
``shots``        several photographs of one place become one clean photograph
``rectify``      a tilted photograph as if it had been taken straight down
``match``        points and patches of seabed that two photographs share
``adjust``       places all photographs together: a network of similarities on a plane
``bundle``       places all photographs together in 3-D: positions, angles, lens and seabed points
``colour``       one exposure and one colour for all photographs
``blend``        which photograph shows a place, and seams that do not show
``mosaic``       runs the chain
===============  ==========================================================================================
"""
