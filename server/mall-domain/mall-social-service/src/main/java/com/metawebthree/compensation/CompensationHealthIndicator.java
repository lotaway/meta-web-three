package com.metawebthree.compensation;

import java.sql.Timestamp;
import java.time.LocalDateTime;

import org.springframework.boot.actuate.health.Health;
import org.springframework.boot.actuate.health.HealthIndicator;
import org.springframework.stereotype.Component;

import com.metawebthree.live.domain.repository.LiveOrderRepository;
import com.metawebthree.groupbuying.domain.repository.GroupBuyTeamRepository;

@Component
public class CompensationHealthIndicator implements HealthIndicator {

    private final LiveOrderRepository liveOrderRepository;
    private final GroupBuyTeamRepository groupBuyTeamRepository;

    public CompensationHealthIndicator(
            LiveOrderRepository liveOrderRepository,
            GroupBuyTeamRepository groupBuyTeamRepository) {
        this.liveOrderRepository = liveOrderRepository;
        this.groupBuyTeamRepository = groupBuyTeamRepository;
    }

    @Override
    public Health health() {
        long liveOrders = liveOrderRepository.countPendingCancellations();
        long groupBuyTeams = groupBuyTeamRepository.countExpiredPendingTeams(
                Timestamp.valueOf(LocalDateTime.now()));
        Health.Builder health = liveOrders + groupBuyTeams > 0 ? Health.down() : Health.up();
        return health.withDetail("pendingLiveOrderCompensations", liveOrders)
                .withDetail("pendingGroupBuyCompensations", groupBuyTeams)
                .build();
    }
}
