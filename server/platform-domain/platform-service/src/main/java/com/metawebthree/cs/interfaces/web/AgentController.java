package com.metawebthree.cs.interfaces.web;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.cs.application.AgentService;
import com.metawebthree.cs.domain.model.Agent;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Set;

@RestController
@RequestMapping("/cs/agent")
@Tag(name = "Agent Controller", description = "客服人员接口")
public class AgentController {

    private static final Set<String> STAFF_ROLES = Set.of("ADMIN", "MANAGER");

    private final AgentService agentService;

    public AgentController(AgentService agentService) {
        this.agentService = agentService;
    }

    @Operation(summary = "创建客服")
    @PostMapping("/create")
    public ApiResponse<Agent> create(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestBody CreateRequest request) {
        requireStaffRole(userRole);
        return ApiResponse.success(agentService.create(userId, request.nickname, request.groupId));
    }

    @Operation(summary = "上线")
    @PostMapping("/online")
    public ApiResponse<Void> online(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam Long agentId) {
        requireAgentOwner(userId, userRole, agentId);
        agentService.goOnline(agentId);
        return ApiResponse.success();
    }

    @Operation(summary = "下线")
    @PostMapping("/offline")
    public ApiResponse<Void> offline(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam Long agentId) {
        requireAgentOwner(userId, userRole, agentId);
        agentService.goOffline(agentId);
        return ApiResponse.success();
    }

    @Operation(summary = "忙碌")
    @PostMapping("/busy")
    public ApiResponse<Void> busy(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam Long agentId) {
        requireAgentOwner(userId, userRole, agentId);
        agentService.setBusy(agentId);
        return ApiResponse.success();
    }

    @Operation(summary = "删除客服")
    @DeleteMapping("/delete/{agentId}")
    public ApiResponse<Void> delete(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @PathVariable Long agentId) {
        requireAgentOwner(userId, userRole, agentId);
        agentService.delete(agentId);
        return ApiResponse.success();
    }

    @Operation(summary = "在线列表")
    @GetMapping("/online")
    public ApiResponse<List<Agent>> onlineList(
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole) {
        requireStaffRole(userRole);
        return ApiResponse.success(agentService.listOnline());
    }

    @Operation(summary = "当前客服信息")
    @GetMapping("/me")
    public ApiResponse<Agent> myAgent(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole) {
        requireStaffRole(userRole);
        return agentService.findByAdminId(userId)
                .map(ApiResponse::success)
                .orElse(ApiResponse.error(
                        com.metawebthree.common.enums.ResponseStatus.NOT_FOUND));
    }

    @Operation(summary = "根据ID查询")
    @GetMapping("/get")
    public ApiResponse<Agent> get(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam Long agentId) {
        requireAgentOwner(userId, userRole, agentId);
        return agentService.findById(agentId)
                .map(ApiResponse::success)
                .orElse(ApiResponse.error(
                        com.metawebthree.common.enums.ResponseStatus.NOT_FOUND));
    }

    private Agent requireAgentOwner(Long userId, String userRole, Long agentId) {
        requireStaffRole(userRole);
        Agent agent = agentService.findById(agentId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Agent not found"));
        if (!"ADMIN".equals(userRole) && !userId.equals(agent.getAdminId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied");
        }
        return agent;
    }

    private void requireStaffRole(String userRole) {
        if (!STAFF_ROLES.contains(userRole)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Staff role is required");
        }
    }

    public static class CreateRequest {
        public String nickname;
        public Long groupId;
    }
}
