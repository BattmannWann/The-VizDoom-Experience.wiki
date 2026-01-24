Below is a curated list of resources for reference when creating maps in DOOM. This will be a variety of websites and videos:


## Videos

- [Basics and Fundamentals of Doom Mapping](https://www.youtube.com/watch?v=EKYf8BDYECw) - This tutorial makes use of Ultimate DOOM Builder, GZDOOM, and Slade3


## Websites

- [Official ViZDoom Documentation](https://vizdoom.farama.org/environments/creating_custom/)

- [Slade3 Website](https://slade.mancubus.net/index.php?page=downloads): This project has not used SLADE3

- [Doom Builder](http://www.doombuilder.com/index.php?p=downloads): This project used UltimateDoomBuilder, where a link is provided on this page

- [How to use ACS Scripting Language](https://zdoom.org/wiki/ACS)

- [Understanding Console Variables in DOOM](https://zdoom.org/wiki/CVARs)

- [Understanding Console Commands in DOOM](https://zdoom.org/wiki/CCMDs)

- [ZDoom](https://zdoom.org/downloads): Useful software packages that provide modern DOOM game support and rendering. This project has utilised the Windows GZDoom software specifically, for its compatibility with UltimateDoomBuilder. This page also provides additional information and links for custom DOOM map making. 
---

### Some Notes:

- A common workflow uses both Slade3 and Doom Builder

- ACS is used to program custom logic and rewards

- GZDOOM is an extension of ZDOOM that was intended for modding specifics. However, this seems to have 'died down' and ZDOOM still stands as the main player

- Map making tools seem to be best supported and made for the Windows operating system. Thus, general advice would be to use Windows for map making and WSL/Linux dual boot OS for everything else

---

### More Specific Pointers:

Loading WAD files for the map and additional resources such as .pk3 files (e.g. introducing some kind of mod) can be a finnicky process. Typically, in the configuration files you would use: 

```cfg
doom_game_path = ../wad_files/DOOM2.WAD

doom_scenario_path = ../wad_files/Cacodemon_Recognition_basic.wad
doom_scenario_path = ../mods/Pain_Elemental_Mod.pk3

``` 
But, adding more than one scenario path overwrites the previous one rather than adding both. Careful structure within a .pk3 file is needed if you want the ViZDoom engine (a wrapper of the ZDoom Engine) to pick up on your proposed changes. Thus, the following needs to be used:

```cfg
doom_game_path = ../wad_files/DOOM2.WAD

game_args = -file ../wad_files/Cacodemon_Recognition_basic.wad ../mods/Pain_Elemental_Mod.pk3
```

Specifics on `game_args` can be found in the [ViZDoom Documentation](https://vizdoom.farama.org/api/python/doom_game/) and in the [ZDoom Documentation](https://zdoom.org/w/index.php?title=Command_line_parameters), but essentially it allows for more than one file to be specified for running the game, including `.wad` files and other files like `.pk3` (you will likely need to `Ctrl + f` to find the `game_args` sections).

<br>

For making mods, there are various resources online and thus won't be gone into too much detail here, however, for simple reference, provided here will be the mod used in this project for changing the behaviour of the Pain Elemental enemy.

<br>

**Purpose**: When a Pain Elemental is killed, it will spawn various Lost Soul enemies which immediately attack the player. Training can be done to include moving targets while extracting raw pixel images and passing these as input however, this could be a whole scenario in of itself as there are several overheads when allowing moving targets. For simplicity and to keep a constrained scenario, this behaviour has been disabled. Thus, the Pain Elemental simply disappears on death. 

<br>

**Directory Structure**: 

```
Pain_Elemental_Mod.pk3
│
├── DECORATE.txt       # This file points to the actual decorate script as this is where the game engine will look first for these kinds of files     
└── actors/
    └── decorate.txt        

```
<br>

**decorate.txt File Contents**:

```txt
actor NoSoulPainElemental : PainElemental replaces PainElemental
{
    States
    {
    Death:
        PELE A 8
        PELE B 8
        PELE C 8
        PELE D 8
        Stop
    }
}

```
<br>

**How to Create a .pk3 File**: Once the directories and files have been created, simply compress the file to an archive (make it into a `.zip`) and then change the file extension to `.pk3`. 