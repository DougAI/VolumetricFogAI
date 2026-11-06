#include <memory>
#include <iostream>

#include "PoApp.h"


int main()
{
	//try
	{
		
		static int const skMax = 1;
		SPoAppSettings settings[skMax];
		SPoAppState state[skMax];
		SPoAppResources resources[skMax];
		bool someAlive = true;
		glfwInit();

		while (someAlive)
		{
			someAlive = false;
			for (int i = 0; i < skMax; ++i)
			{
				NPoAppBehavior::run(resources[i], state[i], settings[i]);
				someAlive |= state[i].mPhase != EPoAppPhase::ShutDown;
			}

		}
		glfwTerminate();
	}
	//catch (const std::exception &e)
	//{
	//	std::cout << e.what() << std::endl;
	//	return EXIT_FAILURE;
	//}
	return 0;
}