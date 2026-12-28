package com.metawebthree.recommendation.infrastructure.event;

import com.metawebthree.event.EventPublisher;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.RecommendationBehaviorRecordedEvent;
import com.metawebthree.event.domain.RecommendationGeneratedEvent;
import com.metawebthree.event.domain.RecommendationRuleActivatedEvent;
import com.metawebthree.event.domain.RecommendationRuleCreatedEvent;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;

@Component
public class RecommendationEventPublisher {

    private final EventPublisher eventPublisher;

    public RecommendationEventPublisher(EventPublisher eventPublisher) {
        this.eventPublisher = eventPublisher;
    }

    public void publishRecommendationGenerated(Long recommendationId, Long userId, String scene) {
        RecommendationGeneratedEvent event = RecommendationGeneratedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.RECOMMENDATION_GENERATED)
            .timestamp(Instant.now())
            .recommendationId(recommendationId)
            .userId(userId)
            .scene(scene)
            .build();
        eventPublisher.publish(event, aggregateKey(recommendationId));
    }

    public void publishUserBehaviorRecorded(Long userId, String skuCode, String behaviorType) {
        RecommendationBehaviorRecordedEvent event = RecommendationBehaviorRecordedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.RECOMMENDATION_BEHAVIOR_RECORDED)
            .timestamp(Instant.now())
            .userId(userId)
            .skuCode(skuCode)
            .behaviorType(behaviorType)
            .build();
        eventPublisher.publish(event, aggregateKey(userId));
    }

    public void publishRuleCreated(Long ruleId, String ruleName, String scene) {
        RecommendationRuleCreatedEvent event = RecommendationRuleCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.RECOMMENDATION_RULE_CREATED)
            .timestamp(Instant.now())
            .ruleId(ruleId)
            .ruleName(ruleName)
            .scene(scene)
            .build();
        eventPublisher.publish(event, aggregateKey(ruleId));
    }

    public void publishRuleActivated(Long ruleId) {
        RecommendationRuleActivatedEvent event = RecommendationRuleActivatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.RECOMMENDATION_RULE_ACTIVATED)
            .timestamp(Instant.now())
            .ruleId(ruleId)
            .build();
        eventPublisher.publish(event, aggregateKey(ruleId));
    }

    private String aggregateKey(Long id) {
        return id == null ? null : id.toString();
    }
}
