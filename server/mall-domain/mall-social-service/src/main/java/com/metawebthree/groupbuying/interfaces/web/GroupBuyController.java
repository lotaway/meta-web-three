package com.metawebthree.groupbuying.interfaces.web;

import java.util.List;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.groupbuying.application.GroupBuyApplicationService;
import com.metawebthree.groupbuying.domain.model.GroupBuyActivityDO;
import com.metawebthree.groupbuying.domain.model.GroupBuyOrderDO;
import com.metawebthree.groupbuying.domain.model.GroupBuyTeamDO;

@RestController
@RequestMapping("/groupbuy")
public class GroupBuyController {

    private final GroupBuyApplicationService applicationService;

    public GroupBuyController(GroupBuyApplicationService applicationService) {
        this.applicationService = applicationService;
    }

    @GetMapping("/activities")
    public List<GroupBuyActivityDO> getActiveActivities() {
        return applicationService.getActiveActivities();
    }

    @GetMapping("/teams/{teamId}")
    public GroupBuyTeamDO getTeam(@PathVariable Long teamId) {
        return applicationService.getTeamById(teamId);
    }

    @PostMapping("/activities/{activityId}/teams")
    public Long createGroup(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long activityId,
            @RequestBody GroupBuyOrderRequest request) {
        return applicationService.createGroup(userId, activityId,
                request.shippingAddressId(), request.requestId(), request.remark());
    }

    @PostMapping("/teams/{teamId}/join")
    public Long joinGroup(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long teamId,
            @RequestBody GroupBuyOrderRequest request) {
        return applicationService.joinGroup(userId, teamId,
                request.shippingAddressId(), request.requestId(), request.remark());
    }

    @GetMapping("/teams/{teamId}/orders")
    public List<GroupBuyOrderDO> getTeamOrders(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long teamId) {
        GroupBuyTeamDO team = applicationService.getTeamById(teamId);
        List<GroupBuyOrderDO> orders = applicationService.getTeamOrders(teamId);
        if (team == null || (!userId.equals(team.getLeaderId())
                && orders.stream().noneMatch(order -> userId.equals(order.getUserId())))) {
            throw new IllegalArgumentException("Current user is not a member of this group");
        }
        return orders;
    }

    public record GroupBuyOrderRequest(Long shippingAddressId, String requestId, String remark) {
    }
}
