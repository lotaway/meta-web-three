package com.metawebthree.compensation;

import java.util.List;
import java.util.Map;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.groupbuying.application.GroupBuyApplicationService;
import com.metawebthree.groupbuying.domain.model.GroupBuyTeamDO;
import com.metawebthree.live.application.LiveApplicationService;
import com.metawebthree.live.domain.model.LiveOrder;

@RestController
@RequestMapping("/ops/compensations")
public class CompensationOperationsController {

    private final LiveApplicationService liveApplicationService;
    private final GroupBuyApplicationService groupBuyApplicationService;

    public CompensationOperationsController(
            LiveApplicationService liveApplicationService,
            GroupBuyApplicationService groupBuyApplicationService) {
        this.liveApplicationService = liveApplicationService;
        this.groupBuyApplicationService = groupBuyApplicationService;
    }

    @GetMapping
    public Map<String, List<?>> getPendingCompensations(
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole) {
        requireAdmin(userRole);
        return Map.of(
                "liveOrders", liveApplicationService.getPendingLiveOrderCompensations(),
                "groupBuyTeams", groupBuyApplicationService.getPendingGroupBuyCompensations());
    }

    @PostMapping("/live-orders/{liveOrderId}/retry")
    public LiveOrder retryLiveOrder(
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @PathVariable Long liveOrderId) {
        requireAdmin(userRole);
        return liveApplicationService.retryLiveOrderCompensation(liveOrderId);
    }

    @PostMapping("/group-buy-teams/{teamId}/retry")
    public GroupBuyTeamDO retryGroupBuyTeam(
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @PathVariable Long teamId) {
        requireAdmin(userRole);
        return groupBuyApplicationService.retryGroupBuyCompensation(teamId);
    }

    private void requireAdmin(String userRole) {
        if (!"ADMIN".equals(userRole)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Administrator role is required");
        }
    }
}
