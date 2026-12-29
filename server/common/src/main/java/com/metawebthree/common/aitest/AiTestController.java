package com.metawebthree.common.aitest;

import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnMissingBean(AiTestController.class)
@ConditionalOnProperty(prefix = "meta.common.features.ai-test", name = "enabled", havingValue = "true")
@RequestMapping("/ai-test")
public class AiTestController {
    
    @Autowired
    private AiTestService aiTestService;

    @GetMapping("/scenarios")
    public ResponseEntity<?> generateScenarios(
            @RequestParam(value = "service", required = false) String service,
            @RequestParam(value = "category", required = false) String category) {
        
        List<TestScenario> scenarios = aiTestService.generatePerformanceTestScenarios(service, category);
        return ResponseEntity.ok(Map.of(
            "count", scenarios.size(),
            "scenarios", scenarios
        ));
    }

    @GetMapping("/diagnosis/{traceId}")
    public ResponseEntity<?> diagnose(@PathVariable("traceId") String traceId) {
        AiDiagnosisResult result = aiTestService.performAiDiagnosis(traceId);
        return ResponseEntity.ok(result);
    }

    @GetMapping("/suggestions")
    public ResponseEntity<?> getSuggestions(
            @RequestParam(value = "service", required = false) String service) {
        
        List<OptimizationSuggestion> suggestions = aiTestService.generateOptimizationSuggestions(service);
        return ResponseEntity.ok(Map.of(
            "count", suggestions.size(),
            "suggestions", suggestions
        ));
    }

    @PostMapping("/test-flow")
    public ResponseEntity<?> generateTestFlow(@RequestBody TestScenario scenario) {
        String testFlow = aiTestService.generateNaturalLanguageTestFlow(scenario);
        return ResponseEntity.ok(Map.of(
            "scenarioName", scenario.getName(),
            "testFlow", testFlow
        ));
    }

    @GetMapping("/history/{service}")
    public ResponseEntity<?> getPerformanceHistory(@PathVariable("service") String service) {
        AiTestService.ServicePerformanceHistory history = aiTestService.getPerformanceHistory(service);
        if (history == null) {
            return ResponseEntity.ok(Map.of(
                "service", service,
                "message", "No performance history available yet"
            ));
        }
        return ResponseEntity.ok(history);
    }
}
