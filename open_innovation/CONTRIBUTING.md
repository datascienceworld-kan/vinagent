# CONTRIBUTING.md

# 🇻🇳 HƯỚNG DẪN ĐÓNG GÓP – VINAGENT OPEN INNOVATION CHALLENGE

Chào mừng bạn đến với **Vinagent Open Innovation Challenge**!

Gần đây một khái niệm mới đã được đề xuất trong các tài liệu của Anthropic, Gemini, và OpenAI là Agentic SDLC (Agentic Software Development Life Cycle), hứa hẹn tạo ra những thay đổi mới trong cách chúng ta thiết kế, coding, kiểm thử và triển khai sản phẩm phần mềm. Tất cả sẽ được tự động hoá bằng agent, vai trò của con người dịch chuyển dần sang dẫn dắt và ra quyết định. Tôi tin rằng tương lai của ngành lập trình sẽ được định hình bởi sự cộng tác giữa con người và các AI Agent. Thay vì chỉ sử dụng AI như một công cụ hỗ trợ lập trình, chúng ta có thể xây dựng những hệ thống Multi-Agent có khả năng tham gia vào toàn bộ vòng đời phát triển phần mềm (Software Development Life Cycle – SDLC).

Cuộc thi nhằm tạo ra một quy trình phát triển phần mềm dựa Multi-Agent một cách hiệu qủa, thông qua việc sử dụng tính năng của thư viện Vinagent.  Vinagent hướng tới việc trở thành một thư viện mã nguồn mở, giúp mọi người tự động hoá các luồng công việc bằng AI, bao gồm việc thiết kế và phát triển các hệ thống Agentic Software Engineering trong lập trình. Cuộc thi được tổ chức theo mô hình **Open Innovation**, không giới hạn thời gian như Hackathon. Mọi cá nhân và nhóm đều được đóng góp ý tưởng, tính năng, kiến trúc và các ứng dụng thực tiễn vào github repo Vinagent. Chúng tôi trân trọng mời các bạn cùng tham gia và đóng góp những cải tiến nhỏ nhất đến những kiến trúc và sản phẩm hoàn chỉnh.


## 1. Các hạng mục đóng góp (Contribution Tracks)

Người tham gia có thể lựa chọn một hoặc nhiều hạng mục sau:

### 1.1. Agentic SDLC

Thiết kế và phát triển các hệ thống AI Agent có khả năng tham gia vào một hoặc nhiều công đoạn trong vòng đời phát triển phần mềm. Bạn có thể build một hệ thống Multi-agent đơn giản trong quy trình Agentic SDLC, chẳng hạn như ghép nối các Agent tôi gợi ý hoặc triển khai theo các Agent được đóng gói theo cách riêng của bạn:

- Requirements Analysis & Planning Agent: Phân tích yêu cầu và lập kế hoạch phát triển.
- System Design & Architecture Agent: Thiết kế hệ thống và kiến trúc phần mềm.
- Coding & Implementation Agent: Tự động triển khai mã nguồn.
- Testing & QA Agent: Kiểm thử và đảm bảo chất lượng phần mềm.
- Code Review Agent: Đánh giá và review mã nguồn.
- Deployment & DevOps Agent: Tự động hóa quy trình triển khai.
- Monitoring & Observability Agent: Giám sát và phân tích hoạt động của hệ thống.
- Feedback & Iteration Agent: Tiếp nhận phản hồi và đề xuất cải tiến.

Bạn có thể xây dựng một Agent độc lập hoặc kết hợp nhiều Agent thành một quy trình phát triển phần mềm hoàn chỉnh.

### 1.2. Agentic Dashboard

Phát triển giao diện quản trị và giám sát trực quan cho các hệ thống Multi-Agent và quy trình Agentic SDLC. Chẳng hạn như triển khai theo gợi ý:

- Trực quan hóa Workflow và luồng thực thi giữa các Agent.
- Theo dõi trạng thái và tiến trình hoạt động của từng Agent.
- Hiển thị lịch sử thực thi, logs, outputs và kết quả.
- Theo dõi sự tương tác và trao đổi dữ liệu giữa các Agent.
- Quản lý Human-in-the-Loop, hỗ trợ phê duyệt hoặc can thiệp vào quy trình.
- Theo dõi hiệu suất và đánh giá chất lượng hoạt động của Agent.
- Quản lý các phiên làm việc và tiến trình phát triển phần mềm.

Các giải pháp dashboard cần hướng tới khả năng quan sát (Observability), quản trị (Management) và tương tác (Interaction) với hệ thống Agent.

### 1.3. Agentic Innovation

Nghiên cứu, đề xuất và phát triển các ý tưởng, kiến trúc hoặc tính năng mới nhằm mở rộng khả năng của Vinagent và hệ sinh thái Agentic AI. Các hướng triển khai gợi ý:

- Multi-Agent Collaboration và Coordination.
- Workflow Orchestration.
- Phiên bản Terminal cho Vinagent.
- Tích hợp VSCode Extension cho Vinagent.
- Sharing Memory và Context Management.
- Advanced Tool Use và Tool Integration.
- Human-in-the-Loop và Human-Agent Collaboration.
- Agent Evaluation và Benchmarking.
- Agent Self-improvement và Feedback Mechanism.
- Các kiến trúc và ứng dụng Agentic AI mới.

Chúng tôi đặc biệt khuyến khích những ý tưởng có tính đổi mới, có khả năng ứng dụng thực tiễn và có tiềm năng phát triển thành các tính năng cốt lõi của Vinagent.

## 2. Nền tảng công nghệ Vinagent

Vinagent cung cấp các thành phần cơ bản để xây dựng và điều phối hệ thống Multi-Agent:

| Thành phần | Mô tả |
|---|---|
| Static Workflow | Mô hình hóa và điều phối các bước thực thi |
| Agent Node | Xây dựng các Agent chuyên biệt |
| Sharing Memory | Chia sẻ bộ nhớ và ngữ cảnh giữa các Agent |
| Tool Use | Tích hợp và sử dụng các công cụ bên ngoài |
| Human-in-the-Loop | Cho phép con người giám sát, phê duyệt và can thiệp vào quy trình |

Tài liệu hướng dẫn:

https://datascienceworld-kan.github.io/vinagent/get_started/multi_agent/

Người tham gia được khuyến khích tận dụng các thành phần sẵn có của Vinagent để xây dựng các giải pháp mới.



## 3. Quy trình đóng góp (Contribution Workflow)

Mọi đóng góp cần được thực hiện thông qua GitHub Pull Request (PR).

### Bước 1. Fork hoặc checkout repository

Truy cập GitHub repository chính thức của Vinagent Open Innovation Challenge.

Fork repository về tài khoản cá nhân hoặc checkout repository theo quyền truy cập được cấp.

### Bước 2. Tạo Feature Branch

Mỗi tính năng hoặc cải tiến cần được phát triển trên một branch riêng.

Tên branch phải tuân theo cấu trúc:

`[category]-[team]-[submission]`

Trong đó:

- `category`: Hạng mục đóng góp. Các giá trị category được chấp nhận bao gồm `sdlc, dashboard, innovation`
- `team`: Tên cá nhân hoặc đội thi.
- `submission`: Tên submit.

Ví dụ:

```
sdlc-team_alpha-auto_planning
sdlc-team_alpha-review_cycle
dashboard-team_beta-tracking_progress
innovation-team_alpha-bash_terminal
sdlc-khanh-multiagent-reviewer
```

Một đội có thể gửi nhiều submissions cho cùng một hạng mục. Khi đó, hãy tăng số thứ tự submission. Ví dụ: `sdlc-team_alpha-auto_planning_1, sdlc-team_alpha-auto_planning_2`

### Bước 3. Phát triển tính năng

Triển khai tính năng trên Feature Branch của bạn.

Một số nguyên tắc:

- Ưu tiên tận dụng các thành phần và kiến trúc hiện có của Vinagent.
- Đảm bảo tính độc lập, khả năng mở rộng và tái sử dụng của các module.
- Viết code rõ ràng, dễ đọc và dễ bảo trì.
- Bổ sung tài liệu hướng dẫn khi cần thiết.
- Không đưa API keys, passwords, credentials hoặc thông tin nhạy cảm vào repository.
- Không đưa mã nguồn hoặc tài nguyên vi phạm bản quyền vào dự án.

### Bước 4. Record video demo

Mỗi Feature Branch bắt buộc phải có một video demo tính năng được record và upload lên YouTube. Video demo cần:

- Giới thiệu ngắn gọn ý tưởng và mục tiêu của tính năng.
- Trình bày kiến trúc hoặc cách tiếp cận triển khai nếu cần thiết.
- Demonstrate tính năng hoạt động thực tế.
- Thể hiện kết quả đầu ra và giá trị mà tính năng mang lại.

Video cần được upload lên YouTube và có đường dẫn truy cập công khai hoặc không công khai (Unlisted).

**Một Pull Request không có video demo YouTube sẽ chưa được xem là một submission hoàn chỉnh.**

### Bước 5. Tạo Pull Request

Sau khi hoàn thành tính năng và video demo:

1. Push Feature Branch lên GitHub.
2. Tạo Pull Request hướng về repository chính thức.
3. Đính kèm đường dẫn YouTube video demo.
4. Mô tả rõ tính năng, kiến trúc và giá trị đóng góp.
5. Bổ sung hướng dẫn chạy thử nếu cần thiết.

Mỗi Feature Branch tương ứng với một Pull Request.

### Bước 6. Review và tích hợp

Đội ngũ Vinagent sẽ xem xét các Pull Request dựa trên:

- Mức độ hoàn thiện của tính năng.
- Tính đúng đắn và khả năng hoạt động.
- Chất lượng kiến trúc và mã nguồn.
- Khả năng tích hợp với Vinagent.
- Tính đổi mới và giá trị ứng dụng thực tiễn.
- Tài liệu và video demo.

Các Contributor có thể được yêu cầu giải thích, chỉnh sửa hoặc cải tiến tính năng trước khi Pull Request được chấp nhận.

Sau khi được phê duyệt, đóng góp sẽ được tích hợp vào repository chính thức theo quy trình review và merge của dự án.


## 4. Pull Request Template

Mỗi Pull Request cần cung cấp đầy đủ các thông tin sau:

### Submission Information

- Team / Contributor Name:
- Contribution Track: `sdlc` / `dashboard` / `innovation`
- Feature Branch:
- Feature Name:

### Description

Mô tả ngắn gọn vấn đề cần giải quyết, ý tưởng triển khai và chức năng chính của tính năng.

### Architecture & Implementation

Trình bày kiến trúc, các thành phần Agent, Workflow, Memory, Tools hoặc những module được sử dụng.

### Demo Video

YouTube URL:

### How to Run

Hướng dẫn cài đặt và chạy thử tính năng.

### Checklist

- [ ] Đã tạo Feature Branch theo đúng quy định.
- [ ] Đã hoàn thành tính năng.
- [ ] Đã kiểm tra tính năng hoạt động.
- [ ] Đã bổ sung tài liệu hướng dẫn (nếu cần).
- [ ] Đã record và upload video demo lên YouTube.
- [ ] Đã đính kèm đường dẫn video demo trong Pull Request.
- [ ] Đã kiểm tra không có API keys hoặc credentials trong mã nguồn.



## 5. Nguyên tắc cộng đồng (Community Principles)

Vinagent Open Innovation Challenge hướng tới một cộng đồng nghiên cứu và phát triển công nghệ mở. Vì vậy chúng tôi khuyến khích:

- **Open Collaboration:** Chia sẻ kiến thức, ý tưởng và kinh nghiệm.
- **Innovation:** Không giới hạn những ý tưởng mới và cách tiếp cận khác biệt.
- **Engineering Excellence:** Chú trọng chất lượng kỹ thuật, khả năng mở rộng và tính thực tiễn.
- **Knowledge Sharing:** Công khai quá trình nghiên cứu và phát triển để cộng đồng cùng học hỏi.
- **Continuous Contribution:** Khuyến khích đóng góp liên tục thay vì chỉ tham gia một lần.

Mọi Contributor cần tôn trọng các thành viên khác, tuân thủ giấy phép mã nguồn mở và duy trì tinh thần xây dựng trong quá trình cộng tác.

## 6. Cơ hội trở thành Vinagent Contributor

Đây không chỉ là một cuộc thi lập trình mà chúng tôi mong muốn tìm kiếm những người có cùng đam mê nghiên cứu và xây dựng công nghệ Agentic AI để cùng phát triển Vinagent trong dài hạn.

Những Contributor có đóng góp nổi bật sẽ có cơ hội:

- Trở thành thành viên Contributor chính thức trong đội ngũ phát triển Vinagent.
- Tham gia các nhóm nghiên cứu và phát triển công nghệ Agentic AI.
- Kết nối và trao đổi với các chuyên gia trong lĩnh vực AI Engineering.
- Được hỗ trợ chuyên môn trong công việc, nghiên cứu và học tập.
- Cùng tham gia phát triển những dự án và sản phẩm công nghệ thực tế.

Chúng tôi tin rằng những công nghệ có giá trị nhất được xây dựng thông qua sự cộng tác của cộng đồng.

**Let's build the future of Agentic Software Engineering, together!**


# CONTRIBUTING GUIDELINES – VINAGENT OPEN INNOVATION CHALLENGE

Welcome to the **Vinagent Open Innovation Challenge**!

Recently, a new concept has emerged in technical publications and discussions from Anthropic, Gemini, and OpenAI: **Agentic SDLC (Agentic Software Development Life Cycle)**. It promises to bring significant changes to how we design, code, test, and deploy software products. These processes are increasingly being automated by AI Agents, while the role of humans gradually shifts toward providing direction, supervision, and making critical decisions.

I believe the future of software engineering will be shaped by collaboration between humans and AI Agents. Rather than using AI merely as a coding assistant, we can build Multi-Agent systems capable of participating in the entire Software Development Life Cycle (SDLC). The goal of this challenge is to build an efficient Multi-Agent-based software development workflow by leveraging the capabilities of the **Vinagent** library.

Vinagent aims to become an open-source library that enables developers to automate workflows using AI, including designing and developing Agentic Software Engineering systems for software development.

This challenge follows an **Open Innovation** model, without the time constraints of a traditional Hackathon. Individuals and teams are welcome to continuously contribute ideas, features, architectures, and practical applications to the Vinagent GitHub repository. We warmly invite everyone to join us and contribute, from small improvements and individual features to complete architectures and fully functional products.

## 1. Contribution Tracks

Participants can contribute to one or multiple tracks.

### 1.1. Agentic SDLC

Design and develop AI Agent systems capable of participating in one or multiple stages of the Software Development Life Cycle.

Suggested directions:

- Requirements Analysis & Planning Agent.
- System Design & Architecture Agent.
- Coding & Implementation Agent.
- Testing & QA Agent.
- Code Review Agent.
- Deployment & DevOps Agent.
- Monitoring & Observability Agent.
- Feedback & Iteration Agent.

You can build an individual Agent or combine multiple Agents into a complete software development workflow.

### 1.2. Agentic Dashboard

Develop visual management and monitoring interfaces for Multi-Agent systems and Agentic SDLC workflows.

Suggested directions:

- Visualize workflows and execution flows between Agents.
- Monitor the status and progress of individual Agents.
- Display execution history, logs, outputs, and results.
- Track interactions and data exchanges between Agents.
- Manage Human-in-the-Loop processes, including approvals and interventions.
- Monitor Agent performance and evaluate execution quality.
- Manage development sessions and software development progress.

Dashboard solutions should focus on Observability, Management, and Interaction with Agent systems.

### 1.3. Agentic Innovation

Research, propose, and develop new ideas, architectures, or features to extend Vinagent and the broader Agentic AI ecosystem.

Suggested directions:

- Multi-Agent Collaboration and Coordination.
- Workflow Orchestration.
- Sharing Memory and Context Management.
- Advanced Tool Use and Tool Integration.
- Human-in-the-Loop and Human-Agent Collaboration.
- Agent Evaluation and Benchmarking.
- Agent Self-improvement and Feedback Mechanisms.
- New Agentic AI architectures and applications.

We especially encourage innovative ideas with practical applications and the potential to become core features of Vinagent.



## 2. Vinagent Technology Platform

Vinagent provides fundamental components for building and orchestrating Multi-Agent systems:

| Component | Description |
|||
| Static Workflow | Modeling and orchestrating execution steps |
| Agent Node | Building specialized Agents |
| Sharing Memory | Sharing memory and context between Agents |
| Tool Use | Integrating and using external tools |
| Human-in-the-Loop | Enabling human supervision, approval, and intervention |

Documentation:

https://datascienceworld-kan.github.io/vinagent/get_started/multi_agent/

Participants are encouraged to leverage existing Vinagent components to build new solutions.



## 3. Contribution Workflow

All contributions must be submitted through GitHub Pull Requests (PRs).

### Step 1. Fork or Checkout the Repository

Visit the official Vinagent Open Innovation Challenge GitHub repository.

Fork the repository to your personal account or check out the repository according to your access permissions.

### Step 2. Create a Feature Branch

Each feature or improvement must be developed in a separate branch. Branch naming convention:
`[category]-[team]-[submission]`

Where:
- `category`: Contribution track. The accepted ones were `sdlc, dashboard, innovation`.
- `team`: Individual or team name.
- `submission`: Submission sequence number.


For instance:

```
sdlc-team_alpha-auto_planning
sdlc-team_alpha-review_cycle
dashboard-team_beta-tracking_progress
innovation-team_alpha-bash_terminal
sdlc-khanh-multiagent-reviewer
```

Teams can submit multiple contributions within the same track. Increment the submission number for each new contribution like `sdlc-team_alpha-auto_planning_1, sdlc-team_alpha-auto_planning_2`

### Step 3. Implement Your Feature

Develop your feature on your dedicated Feature Branch.

General guidelines:

- Prefer leveraging existing Vinagent components and architecture.
- Ensure modularity, extensibility, and reusability.
- Write clean, readable, and maintainable code.
- Provide documentation when necessary.
- Never commit API keys, passwords, credentials, or sensitive information.
- Do not include copyrighted source code or assets that violate applicable licenses.

### Step 4. Record a Demo Video

Every Feature Branch must include a recorded feature demonstration video uploaded to YouTube.

The demo video should:

- Briefly introduce the feature's idea and objectives.
- Explain the architecture or implementation approach when relevant.
- Demonstrate the feature working in practice.
- Show the outputs and the value delivered by the feature.

Upload the video to YouTube and provide an accessible link, either Public or Unlisted.

**A Pull Request without a YouTube demo video will not be considered a complete submission.**

### Step 5. Create a Pull Request

After completing your feature and demo video:

1. Push your Feature Branch to GitHub.
2. Create a Pull Request targeting the official repository.
3. Include the YouTube demo video URL.
4. Clearly describe the feature, architecture, and contribution value.
5. Provide instructions for running and testing the feature when necessary.

Each Feature Branch must correspond to one Pull Request.

### Step 6. Review and Integration

The Vinagent team will review Pull Requests based on:

- Feature completeness.
- Correctness and functionality.
- Architecture and code quality.
- Compatibility and integration with Vinagent.
- Innovation and practical value.
- Documentation and demo quality.

Contributors may be asked to explain, modify, or improve their features before approval.

Once approved, contributions will be integrated into the official repository following the project's review and merge process.



## 4. Pull Request Template

Every Pull Request must include the following information:

### Submission Information

- Team / Contributor Name:
- Contribution Track: `sdlc` / `dashboard` / `innovation`
- Feature Branch:
- Feature Name:

### Description

Briefly describe the problem being addressed, the proposed solution, and the main functionality.

### Architecture & Implementation

Describe the architecture, Agent components, Workflows, Memory, Tools, or modules involved.

### Demo Video

YouTube URL:

### How to Run

Provide installation and execution instructions.

### Checklist

- [ ] Created a Feature Branch following the naming convention.
- [ ] Implemented the feature.
- [ ] Tested the feature successfully.
- [ ] Added documentation when necessary.
- [ ] Recorded and uploaded the demo video to YouTube.
- [ ] Included the demo video URL in the Pull Request.
- [ ] Verified that no API keys or credentials are included in the source code.



## 5. Community Principles

Vinagent Open Innovation Challenge aims to build an open technology research and development community.

We encourage:

- **Open Collaboration:** Sharing knowledge, ideas, and experience.
- **Innovation:** Exploring new ideas and different approaches without limitations.
- **Engineering Excellence:** Prioritizing technical quality, scalability, and practical applications.
- **Knowledge Sharing:** Making research and development processes accessible for the community to learn from.
- **Continuous Contribution:** Encouraging ongoing contributions rather than one-time participation.

All Contributors are expected to respect other community members, comply with open-source licensing requirements, and maintain a constructive collaboration environment.



## 6. Become a Vinagent Contributor

This is more than just a coding competition.

We aim to bring together people who share a passion for researching and building Agentic AI technologies to develop Vinagent in the long term.

Outstanding Contributors will have opportunities to:

- Become official Contributors within the Vinagent development team.
- Participate in Agentic AI research and development groups.
- Connect and collaborate with experts in AI Engineering.
- Receive professional guidance and support in their careers, research, and education.
- Collaborate on real-world technology projects and products.

We believe that the most valuable technologies are built through community collaboration.

**Let's build the future of Agentic Software Engineering, together!**
