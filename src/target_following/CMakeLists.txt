cmake_minimum_required(VERSION 3.8)
project(target_following)
find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/run_target_following.py
  DESTINATION lib/${PROJECT_NAME} RENAME target_following)
install(FILES scripts/follow_target.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(FILES README.md DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_follow_target test/test_follow_target.py)
endif()
ament_package()
