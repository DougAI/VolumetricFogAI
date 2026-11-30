#pragma once

/* Procedural test scene for the fog demo (no downloaded assets).
*	Writes a Wavefront .obj made of axis-aligned boxes around the viking room (z up, room at the origin,
*	room floor at z ~ -0.11):
*	  - a 16 x 16 ground slab
*	  - a row of tall square pillars behind the room (y = -2.4)
*	  - a wall with four window openings and a central arch-like doorway further back (y = -4)
*	With a light travelling towards +y the pillars and windows cut sharp shafts through the fog towards
*	the default camera, and moving cameras get real disocclusions behind the pillars.
*/

#include <string>

namespace NPoFogTestSceneBehavior
{
	// Writes the .obj to 'path' (overwrites) and returns the number of triangles.
	int write_obj(std::string const &path);
}
