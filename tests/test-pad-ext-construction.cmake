foreach(axis RANGE 0 3)
    foreach(case empty regular-empty empty-cancel crop circular-crop circular-positive circular-positive-right circular-negative)
        execute_process(
            COMMAND "${TEST_EXECUTABLE}" --test-pad-ext-construction "${case}" "${axis}"
            RESULT_VARIABLE result
            OUTPUT_VARIABLE output
            ERROR_VARIABLE error
            TIMEOUT 10)

        if(case STREQUAL "empty" OR case STREQUAL "regular-empty" OR case STREQUAL "empty-cancel" OR case STREQUAL "crop" OR case STREQUAL "circular-crop")
            if(NOT result STREQUAL "0")
                message(FATAL_ERROR "${case} axis ${axis} failed: ${result}\n${output}\n${error}")
            endif()
        else()
            set(expected "a->ne[${axis}] > 0 || (int64_t) lp${axis} + rp${axis} == 0")
            string(FIND "${output}\n${error}" "GGML_ASSERT(${expected}) failed" diagnostic)
            if(result STREQUAL "0" OR result MATCHES "[Tt]imeout|[Tt]imed out" OR diagnostic EQUAL -1)
                message(FATAL_ERROR "${case} axis ${axis} did not fail as expected: ${result}\n${output}\n${error}")
            endif()
        endif()
    endforeach()
endforeach()
