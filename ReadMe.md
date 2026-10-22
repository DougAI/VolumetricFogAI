# Vulkan and Slang Repo for Self-Education

## Goal
Gain a deeper understanding of how the different pieces of Vulkan fit together, along with how Slang's reflection api can help alleviate workflow friction in graphics by using structs to categorize what the data is for.

## Anti-Goal
Abstraction and systematization are the enemy. I want to see in all its painful glory how the various pieces of data fit together!
Categorization of data into structs is the primary way of expressing this. We could get pedantic and say technically <x> or <y> is an abstraction in this codebase and thats totally fair. I really just mean to say that anything that adds a mental hurdle to how the data relates to eachother is going to be avoided within reason.

## Why
I found that a lot of the tutorials on Vulkan and Slang were great for getting a prototype together. There are even some great attempts at tutorials that extend beyond the basic implementation.
For me though, I tend to want insight on what is going on with the data, and how it fits together. Tutorials try to explain that in plain text, but then in code will either do the briefest implementation, or they will jump right to broad abstraction. 
So rather than follow a bunch of different tutorials to build something I half understand, I am challenging myself to leverage a coding style that forces me to deeply understand the Vulkan and Slang. By doing this I should be able to determine for myself what kind of abstractions I feel are worth it in future applications that I make.


## Code Style Restrictions
Organize data across structs by category + usage. 
- e.g. S**VulkanDevice**_State_ S**VulkanDevice**_Resources_ S**VulkanDevice**_Settings_
- Functionally this does nothing. I could have all these things in a single struct.
- Mentally this helps me map out how data is going to be used with the system
- The resources struct may acts as a reminder that I need to acquire and release
- The settings struct will signal that I can not change this without recreating a corresponding instance
- The state struct is for tracking dynamic data.
- It's not a perfect system, but this restriction's job is to force me to try to understand the relationship a particular piece of data has within program. 


Explicit inputs to functions.
- I try not to pass in more than I need into functions. 
- This may mean only passing a couple members of a struct into a function instead of the whole struct.
- I am not dogmatic about it though. If it's a lot of parameters to pass then I'll just pass the whole struct as a single one.
- Note : I tend to find the "CreateInfo" paradigm of Vulkan to be obnoxiously verbose compared to having a large set of parameters on the function itself. This is a preference thing, that probably comes about more as a result of me just building something for me, and not focusing on building an infinitely extensible system with backwards cmopatability.

Minimal usage of member pointers (smart or not).
- A major goal is to understand how the data all relates to eachother. Pointers cheat that heavily.
- a pointer makes it less evident where that data is kept, and what lifetime dependencies exist
- This forces me to be way more intentional about where data goes.

Member functions are avoided because they don't map well when data is organized by its use instead of its "purpose." 
  For example, there isn't a "butter bot" with a "serve butter" function that takes a "butter" object. 
  ```
    class ButterBot {
      float BatteryPower = 50;
      float MaxMoveSpeed = 10;
      void ServeButter(Butter &butterInstance);  
    }
  ```
  It would be more like
  ```
    struct ButterBotState{
      float BatteryPower = 50;
    };
    struct ButterBotSettings{
      float MaxMoveSpeed = 10;
    };
    namespace ButterBotBehavior
    {
      void ServeButter(ButterBotState &inOutBotState, Butter &inOutButterInstance, ButterBotSettings const &settings)
    }
  ```
This might requires some explanation as to why, but the choice between storing a function in the state and settings struct becomes semi arbitrary as a lot of the related behaviors will use both sets of data. 
As a result, I find it makes more sense to label a namespace with the same <Category><Usage> style that I label the structs with and then shove the functions in there.

**The purpose of imposing these restrictions is purely to help me in studying the data of Vulkan and Slang systems. This is not an exercise of optimization, nor an exercise in building a highly featured tool, nor is it a showcase of a high quality code.**


## Results So Far

I have made a lot of progress on my goal. The restrictions I imposed on myself have really helped with understanding the Vulkan and Slang frameworks. This has been way more productive than reading articles, docs, and following tutorials. There are a lot of features of Vulkan and Slang that I want to explore more still. I will be able to make much better informed choices on future projects with Vulkan and Slang. Especially since I will no longer need to impose these restrictions on myself.




## TODO 
I really want to rework how I leveraged shader reflection to automate writes in the demo. It really is just a demo based off the slang articles on parameter blocks and shader cursors.
The implementation is truly a rough and dirty version. Ideally it would be factored into parts that are less obtuse and are modeled more like the rest of the coding style.

I also want to get bindless rendering working. I took a few half-hearted stabs at it. While in principle I get it, I just haven't been able to nail down a good breakdown of it.

I think if I can get bindless rendering then I'll be able to get gpu driven rendering going. That opens a potential huge can of worms and ultimately make it too difficult to follow whats going on.

At that point I will probably have outgrown the usefulness of the coding style and organization of this codebase will be better off building from scratch.


